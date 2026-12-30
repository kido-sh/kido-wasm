use std::sync::Arc;

use crate::memory::GuestRam;
use crate::pci::{
    VIRTIO_COMMON_LEN, VIRTIO_COMMON_OFF, VIRTIO_DEVICE_LEN, VIRTIO_DEVICE_OFF, VIRTIO_ISR_LEN,
    VIRTIO_ISR_OFF, VIRTIO_NOTIFY_LEN, VIRTIO_NOTIFY_MULT, VIRTIO_NOTIFY_OFF,
};
use crate::pci_msi::{
    MsixState, PAGE16K_BAR0_COMMON_OFF, PAGE16K_BAR0_DEVICE_OFF, PAGE16K_BAR0_ISR_OFF,
    PAGE16K_BAR0_NOTIFY_OFF, PAGE16K_BAR0_STRIDE,
};
use crate::virtio::blk::{BlockBackend, VirtioBlk};
use crate::virtio::queue::{VirtQueue, VirtQueueSnapshot};
use crate::virtio::{
    VirtioDevice, VirtioDeviceSnapshot, VIRTIO_F_VERSION_1, VIRTIO_STATUS_DEVICE_NEEDS_RESET,
    VIRTIO_STATUS_DRIVER_OK, VIRTIO_STATUS_FEATURES_OK,
};

const COMMON_DEVICE_FEATURE_SELECT: u64 = 0x00;
const COMMON_DEVICE_FEATURE: u64 = 0x04;
const COMMON_DRIVER_FEATURE_SELECT: u64 = 0x08;
const COMMON_DRIVER_FEATURE: u64 = 0x0c;
const COMMON_MSIX_CONFIG: u64 = 0x10;
const COMMON_NUM_QUEUES: u64 = 0x12;
const COMMON_DEVICE_STATUS: u64 = 0x14;
const COMMON_CONFIG_GENERATION: u64 = 0x15;
const COMMON_QUEUE_SELECT: u64 = 0x16;
const COMMON_QUEUE_SIZE: u64 = 0x18;
const COMMON_QUEUE_MSIX_VECTOR: u64 = 0x1a;
const COMMON_QUEUE_ENABLE: u64 = 0x1c;
const COMMON_QUEUE_NOTIFY_OFF: u64 = 0x1e;
const COMMON_QUEUE_DESC: u64 = 0x20;
const COMMON_QUEUE_DESC_HI: u64 = 0x24;
const COMMON_QUEUE_DRIVER: u64 = 0x28;
const COMMON_QUEUE_DRIVER_HI: u64 = 0x2c;
const COMMON_QUEUE_DEVICE: u64 = 0x30;
const COMMON_QUEUE_DEVICE_HI: u64 = 0x34;

const MSIX_NO_VECTOR: u16 = 0xffff;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtioPciSnapshot {
    pub device_feature_select: u32,
    pub driver_feature_select: u32,
    pub driver_features: u64,
    pub device_status: u8,
    pub queue_select: u16,
    pub isr_status: u8,
    pub intx_disabled: bool,
    pub bus_master: bool,
    pub msix_config_vector: u16,
    pub queue_msix_vectors: Vec<u16>,
    pub queues: Vec<VirtQueueSnapshot>,
    pub device: VirtioDeviceSnapshot,
}

pub struct VirtioPciDevice {
    device: Box<dyn VirtioDevice>,
    device_feature_select: u32,
    driver_feature_select: u32,
    driver_features: u64,
    device_status: u8,
    queue_select: u16,
    isr_status: u8,
    intx_disabled: bool,
    bus_master: bool,
    queues: Vec<VirtQueue>,
    msix: Option<Arc<MsixState>>,
    msix_config_vector: u16,
    queue_msix_vectors: Vec<u16>,
}

impl VirtioPciDevice {
    pub fn new(device: Box<dyn VirtioDevice>) -> Self {
        let queues: Vec<VirtQueue> = device
            .queue_max_sizes()
            .iter()
            .map(|&max| VirtQueue::new(max))
            .collect();
        let queue_msix_vectors = vec![MSIX_NO_VECTOR; queues.len()];
        Self {
            device,
            device_feature_select: 0,
            driver_feature_select: 0,
            driver_features: 0,
            device_status: 0,
            queue_select: 0,
            isr_status: 0,
            intx_disabled: false,
            bus_master: true,
            queues,
            msix: None,
            msix_config_vector: MSIX_NO_VECTOR,
            queue_msix_vectors,
        }
    }

    pub fn attach_msix(&mut self, msix: Arc<MsixState>) {
        let max_vec = msix.num_vectors();
        if self.msix_config_vector >= max_vec {
            self.msix_config_vector = MSIX_NO_VECTOR;
        }
        for vec in &mut self.queue_msix_vectors {
            if *vec >= max_vec {
                *vec = MSIX_NO_VECTOR;
            }
        }
        self.msix = Some(msix);
    }

    fn raise_queue_irq(&mut self, queue_index: usize) {
        if let Some(ref msix) = self.msix {
            if msix.enabled() {
                let vec = self
                    .queue_msix_vectors
                    .get(queue_index)
                    .copied()
                    .unwrap_or(MSIX_NO_VECTOR);
                if vec != MSIX_NO_VECTOR {
                    let _ = msix.fire(vec);
                }
                return;
            }
        }
        self.isr_status |= 1;
    }

    pub fn pci_device_id(&self) -> u16 {
        self.device.pci_device_id()
    }

    pub fn pci_subsystem_id(&self) -> u16 {
        self.device.pci_subsystem_id()
    }

    pub fn pci_class_code(&self) -> u32 {
        self.device.pci_class_code()
    }

    #[inline]
    pub fn isr_pending(&self) -> bool {
        self.isr_status != 0
    }

    #[inline]
    pub fn irq_asserted(&self) -> bool {
        if self.msix.as_ref().is_some_and(|m| m.enabled()) {
            return false;
        }
        self.isr_status != 0 && !self.intx_disabled
    }

    pub fn set_intx_disabled(&mut self, disabled: bool) {
        self.intx_disabled = disabled;
    }

    pub fn set_bus_master(&mut self, enabled: bool) {
        self.bus_master = enabled;
    }

    fn reset(&mut self) {
        self.device_feature_select = 0;
        self.driver_feature_select = 0;
        self.driver_features = 0;
        self.device_status = 0;
        self.queue_select = 0;
        self.isr_status = 0;
        self.msix_config_vector = MSIX_NO_VECTOR;
        self.queue_msix_vectors.fill(MSIX_NO_VECTOR);
        if let Some(ref msix) = self.msix {
            msix.reset_pba();
        }
        for q in &mut self.queues {
            q.reset();
        }
        self.device.reset();
    }

    #[inline]
    fn cap_regions(&self) -> (u64, u64, u64, u64, u64, u64, u64, u64) {
        if self.msix.is_some() {
            (
                PAGE16K_BAR0_COMMON_OFF as u64,
                VIRTIO_COMMON_LEN as u64,
                PAGE16K_BAR0_ISR_OFF as u64,
                VIRTIO_ISR_LEN as u64,
                PAGE16K_BAR0_DEVICE_OFF as u64,
                PAGE16K_BAR0_STRIDE as u64,
                PAGE16K_BAR0_NOTIFY_OFF as u64,
                PAGE16K_BAR0_STRIDE as u64,
            )
        } else {
            (
                VIRTIO_COMMON_OFF as u64,
                VIRTIO_COMMON_LEN as u64,
                VIRTIO_ISR_OFF as u64,
                VIRTIO_ISR_LEN as u64,
                VIRTIO_DEVICE_OFF as u64,
                VIRTIO_DEVICE_LEN as u64,
                VIRTIO_NOTIFY_OFF as u64,
                VIRTIO_NOTIFY_LEN as u64,
            )
        }
    }

    pub fn bar_read(&mut self, offset: u64, data: &mut [u8]) {
        let Some(end) = offset.checked_add(data.len() as u64) else {
            data.fill(0);
            return;
        };
        let (common_off, common_len, isr_off, isr_len, dev_off, dev_len, _, _) = self.cap_regions();
        if offset >= common_off && end <= common_off + common_len {
            self.read_common_cfg(offset - common_off, data);
        } else if offset >= isr_off && end <= isr_off + isr_len {
            data.fill(0);
            if offset == isr_off && !data.is_empty() {
                let old = self.isr_status;
                self.isr_status = 0;
                data[0] = old;
            }
        } else if offset >= dev_off && end <= dev_off + dev_len {
            self.device.read_config(offset - dev_off, data);
        } else {
            data.fill(0);
        }
    }

    pub fn bar_write(&mut self, offset: u64, data: &[u8], mem: &mut GuestRam) {
        let Some(end) = offset.checked_add(data.len() as u64) else {
            return;
        };
        let (common_off, common_len, _, _, dev_off, dev_len, notify_off, notify_len) =
            self.cap_regions();
        if offset >= common_off && end <= common_off + common_len {
            self.write_common_cfg(offset - common_off, data, mem);
        } else if offset >= notify_off && end <= notify_off + notify_len {
            let rel = offset - notify_off;
            let q_idx = (rel / VIRTIO_NOTIFY_MULT as u64) as u16;
            self.handle_notify(q_idx, mem);
        } else if offset >= dev_off && end <= dev_off + dev_len {
            self.device.write_config(offset - dev_off, data);
        }
    }

    fn read_common_cfg(&self, off: u64, data: &mut [u8]) {
        let q = self.queues.get(self.queue_select as usize);
        match (off, data.len()) {
            (COMMON_DEVICE_FEATURE_SELECT, 4) => {
                data.copy_from_slice(&self.device_feature_select.to_le_bytes());
            }
            (COMMON_DEVICE_FEATURE, 4) => {
                let feats = self.device.features();
                let word = match self.device_feature_select {
                    0 => feats as u32,
                    1 => (feats >> 32) as u32,
                    _ => 0,
                };
                data.copy_from_slice(&word.to_le_bytes());
            }
            (COMMON_DRIVER_FEATURE_SELECT, 4) => {
                data.copy_from_slice(&self.driver_feature_select.to_le_bytes());
            }
            (COMMON_DRIVER_FEATURE, 4) => {
                let word = match self.driver_feature_select {
                    0 => self.driver_features as u32,
                    1 => (self.driver_features >> 32) as u32,
                    _ => 0,
                };
                data.copy_from_slice(&word.to_le_bytes());
            }
            (COMMON_MSIX_CONFIG, 2) => {
                data.copy_from_slice(&self.msix_config_vector.to_le_bytes());
            }
            (COMMON_NUM_QUEUES, 2) => {
                data.copy_from_slice(&(self.queues.len() as u16).to_le_bytes());
            }
            (COMMON_DEVICE_STATUS, 1) => data[0] = self.device_status,
            (COMMON_CONFIG_GENERATION, 1) => data[0] = 0,
            (COMMON_QUEUE_SELECT, 2) => {
                data.copy_from_slice(&self.queue_select.to_le_bytes());
            }
            (COMMON_QUEUE_SIZE, 2) => {
                let sz = q.map_or(0u16, VirtQueue::size);
                data.copy_from_slice(&sz.to_le_bytes());
            }
            (COMMON_QUEUE_MSIX_VECTOR, 2) => {
                let vec = self
                    .queue_msix_vectors
                    .get(self.queue_select as usize)
                    .copied()
                    .unwrap_or(MSIX_NO_VECTOR);
                data.copy_from_slice(&vec.to_le_bytes());
            }
            (COMMON_QUEUE_ENABLE, 2) => {
                let en = u16::from(q.is_some_and(VirtQueue::enabled));
                data.copy_from_slice(&en.to_le_bytes());
            }
            (COMMON_QUEUE_NOTIFY_OFF, 2) => {
                let noff = if q.is_some() { self.queue_select } else { 0 };
                data.copy_from_slice(&noff.to_le_bytes());
            }
            (COMMON_QUEUE_DESC, 8) => {
                data.copy_from_slice(&q.map_or(0u64, VirtQueue::desc_table).to_le_bytes());
            }
            (COMMON_QUEUE_DESC, 4) => {
                data.copy_from_slice(&q.map_or(0u32, |vq| vq.desc_table() as u32).to_le_bytes());
            }
            (COMMON_QUEUE_DESC_HI, 4) => {
                data.copy_from_slice(
                    &q.map_or(0u32, |vq| (vq.desc_table() >> 32) as u32)
                        .to_le_bytes(),
                );
            }
            (COMMON_QUEUE_DRIVER, 8) => {
                data.copy_from_slice(&q.map_or(0u64, VirtQueue::avail_ring).to_le_bytes());
            }
            (COMMON_QUEUE_DRIVER, 4) => {
                data.copy_from_slice(&q.map_or(0u32, |vq| vq.avail_ring() as u32).to_le_bytes());
            }
            (COMMON_QUEUE_DRIVER_HI, 4) => {
                data.copy_from_slice(
                    &q.map_or(0u32, |vq| (vq.avail_ring() >> 32) as u32)
                        .to_le_bytes(),
                );
            }
            (COMMON_QUEUE_DEVICE, 8) => {
                data.copy_from_slice(&q.map_or(0u64, VirtQueue::used_ring).to_le_bytes());
            }
            (COMMON_QUEUE_DEVICE, 4) => {
                data.copy_from_slice(&q.map_or(0u32, |vq| vq.used_ring() as u32).to_le_bytes());
            }
            (COMMON_QUEUE_DEVICE_HI, 4) => {
                data.copy_from_slice(
                    &q.map_or(0u32, |vq| (vq.used_ring() >> 32) as u32)
                        .to_le_bytes(),
                );
            }
            _ => data.fill(0),
        }
    }

    fn write_common_cfg(&mut self, off: u64, data: &[u8], mem: &GuestRam) {
        let q_sel = self.queue_select as usize;
        match (off, data.len()) {
            (COMMON_DEVICE_FEATURE_SELECT, 4) => {
                self.device_feature_select = u32::from_le_bytes(data.try_into().unwrap());
            }
            (COMMON_DRIVER_FEATURE_SELECT, 4) => {
                self.driver_feature_select = u32::from_le_bytes(data.try_into().unwrap());
            }
            (COMMON_DRIVER_FEATURE, 4) => {
                if (self.device_status & VIRTIO_STATUS_FEATURES_OK) != 0 {
                    return;
                }
                let val = u32::from_le_bytes(data.try_into().unwrap()) as u64;
                match self.driver_feature_select {
                    0 => {
                        self.driver_features =
                            (self.driver_features & 0xffff_ffff_0000_0000) | val;
                    }
                    1 => {
                        self.driver_features =
                            (self.driver_features & 0x0000_0000_ffff_ffff) | (val << 32);
                    }
                    _ => {}
                }
            }
            (COMMON_MSIX_CONFIG, 2) => {
                let vec = u16::from_le_bytes(data.try_into().unwrap());
                self.msix_config_vector = match self.msix {
                    Some(ref m) if vec < m.num_vectors() => vec,
                    _ => MSIX_NO_VECTOR,
                };
            }
            (COMMON_DEVICE_STATUS, 1) => {
                let mut status = data[0];
                if status == 0 {
                    self.reset();
                    return;
                }
                let needs_reset = self.device_status & VIRTIO_STATUS_DEVICE_NEEDS_RESET;
                let was_features_ok = (self.device_status & VIRTIO_STATUS_FEATURES_OK) != 0;
                if (status & VIRTIO_STATUS_FEATURES_OK) != 0 && !was_features_ok {
                    let offered = self.device.features();
                    let valid = (self.driver_features & !offered) == 0
                        && (self.driver_features & VIRTIO_F_VERSION_1) != 0;
                    if !valid {
                        status &= !VIRTIO_STATUS_FEATURES_OK;
                    }
                }
                if (status & VIRTIO_STATUS_DRIVER_OK) != 0
                    && (status & VIRTIO_STATUS_FEATURES_OK) == 0
                {
                    status &= !VIRTIO_STATUS_DRIVER_OK;
                }
                self.device_status = status | needs_reset;
            }
            (COMMON_QUEUE_SELECT, 2) => {
                self.queue_select = u16::from_le_bytes(data.try_into().unwrap());
            }
            (COMMON_QUEUE_SIZE, 2) => {
                let sz = u16::from_le_bytes(data.try_into().unwrap());
                if let Some(q) = self.queues.get_mut(q_sel) {
                    q.set_size(sz);
                }
            }
            (COMMON_QUEUE_MSIX_VECTOR, 2) => {
                let vec = u16::from_le_bytes(data.try_into().unwrap());
                if let Some(slot) = self.queue_msix_vectors.get_mut(q_sel) {
                    *slot = match self.msix {
                        Some(ref m) if vec < m.num_vectors() => vec,
                        _ => MSIX_NO_VECTOR,
                    };
                }
            }
            (COMMON_QUEUE_ENABLE, 2) => {
                let val = u16::from_le_bytes(data.try_into().unwrap());
                if val == 1 {
                    if let Some(q) = self.queues.get_mut(q_sel) {
                        let _ = q.enable(mem);
                    }
                }
            }
            (COMMON_QUEUE_DESC, 8) => {
                let addr = u64::from_le_bytes(data.try_into().unwrap());
                if let Some(q) = self.queues.get_mut(q_sel) {
                    q.set_desc_table(addr);
                }
            }
            (COMMON_QUEUE_DESC, 4) => {
                let lo = u32::from_le_bytes(data.try_into().unwrap());
                if let Some(q) = self.queues.get_mut(q_sel) {
                    q.set_desc_table_low(lo);
                }
            }
            (COMMON_QUEUE_DESC_HI, 4) => {
                let hi = u32::from_le_bytes(data.try_into().unwrap());
                if let Some(q) = self.queues.get_mut(q_sel) {
                    q.set_desc_table_high(hi);
                }
            }
            (COMMON_QUEUE_DRIVER, 8) => {
                let addr = u64::from_le_bytes(data.try_into().unwrap());
                if let Some(q) = self.queues.get_mut(q_sel) {
                    q.set_avail_ring(addr);
                }
            }
            (COMMON_QUEUE_DRIVER, 4) => {
                let lo = u32::from_le_bytes(data.try_into().unwrap());
                if let Some(q) = self.queues.get_mut(q_sel) {
                    q.set_avail_ring_low(lo);
                }
            }
            (COMMON_QUEUE_DRIVER_HI, 4) => {
                let hi = u32::from_le_bytes(data.try_into().unwrap());
                if let Some(q) = self.queues.get_mut(q_sel) {
                    q.set_avail_ring_high(hi);
                }
            }
            (COMMON_QUEUE_DEVICE, 8) => {
                let addr = u64::from_le_bytes(data.try_into().unwrap());
                if let Some(q) = self.queues.get_mut(q_sel) {
                    q.set_used_ring(addr);
                }
            }
            (COMMON_QUEUE_DEVICE, 4) => {
                let lo = u32::from_le_bytes(data.try_into().unwrap());
                if let Some(q) = self.queues.get_mut(q_sel) {
                    q.set_used_ring_low(lo);
                }
            }
            (COMMON_QUEUE_DEVICE_HI, 4) => {
                let hi = u32::from_le_bytes(data.try_into().unwrap());
                if let Some(q) = self.queues.get_mut(q_sel) {
                    q.set_used_ring_high(hi);
                }
            }
            _ => {}
        }
    }

    fn is_ready(&self) -> bool {
        let ready_mask = VIRTIO_STATUS_FEATURES_OK | VIRTIO_STATUS_DRIVER_OK;
        (self.device_status & ready_mask) == ready_mask
            && (self.device_status & VIRTIO_STATUS_DEVICE_NEEDS_RESET) == 0
            && self.bus_master
    }

    fn handle_notify(&mut self, queue_index: u16, mem: &mut GuestRam) {
        if !self.is_ready() {
            return;
        }
        let Some(q) = self.queues.get_mut(queue_index as usize) else {
            return;
        };
        if !q.enabled() {
            return;
        }
        let outcome = self.device.process_queue(queue_index, q, mem);
        if outcome.needs_reset {
            self.device_status |= VIRTIO_STATUS_DEVICE_NEEDS_RESET;
        }
        if outcome.raise_irq {
            self.raise_queue_irq(queue_index as usize);
        }
        if queue_index == 1 && !outcome.needs_reset && self.device.has_pending_rx() {
            if let Some(rxq) = self.queues.get_mut(0) {
                if rxq.enabled() {
                    let rx_out = self.device.process_queue(0, rxq, mem);
                    if rx_out.needs_reset {
                        self.device_status |= VIRTIO_STATUS_DEVICE_NEEDS_RESET;
                    }
                    if rx_out.raise_irq {
                        self.raise_queue_irq(0);
                    }
                }
            }
        }
    }

    pub fn poll_rx(&mut self, now_ms: u64, mem: &mut GuestRam) {
        self.device.poll_device(now_ms);
        if !self.is_ready() || !self.device.has_pending_rx() {
            return;
        }
        if let Some(rxq) = self.queues.get_mut(0) {
            if rxq.enabled() {
                let rx_out = self.device.process_queue(0, rxq, mem);
                if rx_out.needs_reset {
                    self.device_status |= VIRTIO_STATUS_DEVICE_NEEDS_RESET;
                }
                if rx_out.raise_irq {
                    self.raise_queue_irq(0);
                }
            }
        }
    }

    pub fn has_wisp_tx(&self) -> bool {
        self.device.has_wisp_tx()
    }

    pub fn drain_wisp_tx_frame(&mut self) -> Option<Vec<u8>> {
        self.device.drain_wisp_tx_frame()
    }

    pub fn push_wisp_rx_frame(&mut self, frame: &[u8]) {
        self.device.push_wisp_rx_frame(frame);
    }

    pub fn set_wisp_connected(&mut self, connected: bool) {
        self.device.set_wisp_connected(connected);
    }

    pub fn wisp_stream_rx_room(&self, stream_id: u32) -> Option<usize> {
        self.device.wisp_stream_rx_room(stream_id)
    }

    pub fn has_pending_metal_req(&self) -> bool {
        self.device.has_pending_metal_req()
    }

    pub fn take_metal_req(&mut self) -> Option<Vec<u8>> {
        self.device.take_metal_req()
    }

    pub fn metal_reset_gen(&self) -> u64 {
        self.device.metal_reset_gen()
    }

    pub fn set_metal_host_checkpoint(&mut self, blob: Vec<u8>) {
        self.device.set_metal_host_checkpoint(blob);
    }

    pub fn metal_push_input_events(&mut self, raw_events: &[u8]) -> u32 {
        self.device.metal_push_input_events(raw_events)
    }

    pub fn push_virtio_input_events(
        &mut self,
        profile: u8,
        events: &[crate::virtio::VirtioInputEvent],
        mem: &mut GuestRam,
    ) -> bool {
        if !self.device.push_virtio_input_events(profile, events) {
            return false;
        }
        if self.is_ready() && self.device.has_pending_rx() {
            if let Some(rxq) = self.queues.get_mut(0) {
                if rxq.enabled() {
                    let out = self.device.process_queue(0, rxq, mem);
                    if out.needs_reset {
                        self.device_status |= VIRTIO_STATUS_DEVICE_NEEDS_RESET;
                    }
                    if out.raise_irq {
                        self.raise_queue_irq(0);
                    }
                }
            }
        }
        true
    }

    pub fn metal_set_input_caps(&mut self, tier: u32, source_max_hz: u32, cap_flags: u32) {
        self.device
            .metal_set_input_caps(tier, source_max_hz, cap_flags);
    }

    pub fn metal_clear_input_queue(&mut self) {
        self.device.metal_clear_input_queue();
    }

    pub fn flush_pending_metal_completions(&mut self, mem: &mut GuestRam) {
        if !self.is_ready() || !self.device.has_pending_metal_completions() {
            return;
        }
        if let Some(vq0) = self.queues.get_mut(0) {
            if vq0.enabled() {
                let out = self.device.flush_metal_completions(vq0, mem);
                if out.needs_reset {
                    self.device_status |= VIRTIO_STATUS_DEVICE_NEEDS_RESET;
                }
                if out.raise_irq {
                    self.raise_queue_irq(0);
                }
            }
        }
    }

    pub fn complete_metal_req(
        &mut self,
        req_id: u64,
        status: i32,
        arg0: u64,
        arg1: u64,
        extra: &[u8],
        mem: &mut GuestRam,
    ) -> Result<(), String> {
        self.device
            .complete_metal_req(req_id, status, arg0, arg1, extra)?;
        self.flush_pending_metal_completions(mem);
        Ok(())
    }

    pub fn check_metal_snapshot_idle(&self) -> Result<(), String> {
        if self.device.pci_device_id() != crate::pci::PCI_DEVICE_VIRTIO_METAL {
            return Ok(());
        }
        self.device.check_snapshot_idle()?;
        for (idx, q) in self.queues.iter().enumerate() {
            let snap = q.snapshot();
            if snap.next_avail != snap.next_used {
                return Err(format!(
                    "cannot snapshot VirtIO-Metal while VQ{idx} has unconsumed descriptors"
                ));
            }
        }
        Ok(())
    }

    pub fn snapshot(&self) -> Result<VirtioPciSnapshot, String> {
        let device = self.device.snapshot_device_state_checked()?;
        if matches!(device, VirtioDeviceSnapshot::Metal(_)) {
            for (idx, q) in self.queues.iter().enumerate() {
                let snap = q.snapshot();
                if snap.next_avail != snap.next_used {
                    return Err(format!(
                        "cannot snapshot VirtIO-Metal while VQ{idx} has unconsumed descriptors"
                    ));
                }
            }
        }
        Ok(VirtioPciSnapshot {
            device_feature_select: self.device_feature_select,
            driver_feature_select: self.driver_feature_select,
            driver_features: self.driver_features,
            device_status: self.device_status,
            queue_select: self.queue_select,
            isr_status: self.isr_status,
            intx_disabled: self.intx_disabled,
            bus_master: self.bus_master,
            msix_config_vector: self.msix_config_vector,
            queue_msix_vectors: self.queue_msix_vectors.clone(),
            queues: self.queues.iter().map(VirtQueue::snapshot).collect(),
            device,
        })
    }

    pub fn from_snapshot(
        snap: &VirtioPciSnapshot,
        backend: Box<dyn BlockBackend>,
        mem: &GuestRam,
    ) -> Result<Self, String> {
        let VirtioDeviceSnapshot::Blk(ref blk_snap) = snap.device else {
            return Err("snapshot slot is not a VirtIO block device".to_string());
        };
        let blk = VirtioBlk::from_snapshot(backend, blk_snap)?;
        Self::from_snapshot_device(snap, Box::new(blk), mem)
    }

    pub fn from_snapshot_device(
        snap: &VirtioPciSnapshot,
        device: Box<dyn VirtioDevice>,
        mem: &GuestRam,
    ) -> Result<Self, String> {
        if (snap.device_status & VIRTIO_STATUS_FEATURES_OK) != 0 {
            let offered = device.features();
            if (snap.driver_features & !offered) != 0
                || (snap.driver_features & VIRTIO_F_VERSION_1) == 0
            {
                return Err("snapshot VirtIO driver_features invalid for device".to_string());
            }
        }
        let expected_queues = device.queue_max_sizes();
        if snap.queues.len() != expected_queues.len() {
            return Err(format!(
                "virtio queue count mismatch: snapshot has {}, expected {}",
                snap.queues.len(),
                expected_queues.len()
            ));
        }
        let mut queues = Vec::with_capacity(snap.queues.len());
        for (&qsnap, &max_sz) in snap.queues.iter().zip(expected_queues.iter()) {
            if qsnap.max_size == 0
                || !qsnap.max_size.is_power_of_two()
                || qsnap.max_size > max_sz
            {
                return Err(format!(
                    "virtqueue max_size mismatch: snapshot has {}, max allowed {max_sz}",
                    qsnap.max_size
                ));
            }
            queues.push(VirtQueue::from_snapshot(qsnap, mem)?);
        }
        let queue_msix_vectors = if snap.queue_msix_vectors.is_empty() {
            vec![MSIX_NO_VECTOR; queues.len()]
        } else if snap.queue_msix_vectors.len() == queues.len() {
            snap.queue_msix_vectors.clone()
        } else {
            return Err(format!(
                "virtio queue_msix_vectors length mismatch: snapshot has {}, expected {}",
                snap.queue_msix_vectors.len(),
                queues.len()
            ));
        };
        Ok(Self {
            device,
            device_feature_select: snap.device_feature_select,
            driver_feature_select: snap.driver_feature_select,
            driver_features: snap.driver_features,
            device_status: snap.device_status,
            queue_select: snap.queue_select,
            isr_status: snap.isr_status,
            intx_disabled: snap.intx_disabled,
            bus_master: snap.bus_master,
            queues,
            msix: None,
            msix_config_vector: snap.msix_config_vector,
            queue_msix_vectors,
        })
    }
}
