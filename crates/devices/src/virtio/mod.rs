pub mod blk;
pub mod pci;
pub mod queue;

use crate::memory::GuestRam;
use crate::virtio::blk::VirtioBlkSnapshot;
use crate::virtio::queue::VirtQueue;

pub const VIRTIO_STATUS_ACKNOWLEDGE: u8 = 1;
pub const VIRTIO_STATUS_DRIVER: u8 = 2;
pub const VIRTIO_STATUS_DRIVER_OK: u8 = 4;
pub const VIRTIO_STATUS_FEATURES_OK: u8 = 8;
pub const VIRTIO_STATUS_DEVICE_NEEDS_RESET: u8 = 64;

pub const VIRTIO_RING_F_INDIRECT_DESC: u64 = 1u64 << 28;
pub const VIRTIO_F_VERSION_1: u64 = 1u64 << 32;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QueueOutcome {
    pub raise_irq: bool,
    pub needs_reset: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtioNetSnapshot {
    pub mac: [u8; 6],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtioMetalSnapshot {
    pub shm_size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VirtioDeviceSnapshot {
    Blk(VirtioBlkSnapshot),
    Net(VirtioNetSnapshot),
    Metal(VirtioMetalSnapshot),
}

pub trait VirtioDevice: Send {
    fn pci_device_id(&self) -> u16;
    fn pci_subsystem_id(&self) -> u16;
    fn pci_class_code(&self) -> u32;
    fn features(&self) -> u64;
    fn queue_max_sizes(&self) -> &[u16];
    fn read_config(&self, offset: u64, data: &mut [u8]);
    fn process_queue(
        &mut self,
        queue_index: u16,
        queue: &mut VirtQueue,
        mem: &mut GuestRam,
    ) -> QueueOutcome;
    fn reset(&mut self) {}
    fn flush(&mut self) {}
    fn snapshot_blk_state(&self) -> Option<VirtioBlkSnapshot> {
        None
    }
    fn snapshot_device_state(&self) -> Option<VirtioDeviceSnapshot> {
        self.snapshot_blk_state().map(VirtioDeviceSnapshot::Blk)
    }
    fn snapshot_device_state_checked(&self) -> Result<VirtioDeviceSnapshot, String> {
        self.snapshot_device_state()
            .ok_or_else(|| "unsupported VirtIO device for snapshot".to_string())
    }
    fn check_snapshot_idle(&self) -> Result<(), String> {
        Ok(())
    }
    fn poll_device(&mut self, _now_ms: u64) {}
    fn has_pending_rx(&self) -> bool {
        false
    }
    fn drain_wisp_tx_frame(&mut self) -> Option<Vec<u8>> {
        None
    }
    fn push_wisp_rx_frame(&mut self, _frame: &[u8]) {}
    fn set_wisp_connected(&mut self, _connected: bool) {}
    fn wisp_stream_rx_room(&self, _stream_id: u32) -> Option<usize> {
        None
    }
    fn has_pending_metal_req(&self) -> bool {
        false
    }
    fn take_metal_req(&mut self) -> Option<Vec<u8>> {
        None
    }
    fn complete_metal_req(
        &mut self,
        _req_id: u64,
        _status: i32,
        _arg0: u64,
        _arg1: u64,
        _extra: &[u8],
    ) -> Result<(), String> {
        Err("device does not support async Metal completion".to_string())
    }
    fn flush_metal_completions(
        &mut self,
        _queue: &mut VirtQueue,
        _mem: &mut GuestRam,
    ) -> QueueOutcome {
        QueueOutcome::default()
    }
    fn has_pending_metal_completions(&self) -> bool {
        false
    }
    fn metal_reset_gen(&self) -> u64 {
        0
    }
}
