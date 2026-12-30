pub mod blk;
pub mod input;
pub mod pci;
pub mod queue;
pub mod rng;

use crate::memory::GuestRam;
use crate::virtio::blk::VirtioBlkSnapshot;
pub use crate::virtio::input::{
    InputDeviceProfile, VirtioInput, VirtioInputEvent, VirtioInputSnapshot,
    INPUT_PROFILE_KEYBOARD, INPUT_PROFILE_MOUSE, INPUT_PROFILE_TABLET,
};
use crate::virtio::queue::VirtQueue;
pub use crate::virtio::rng::VirtioRngSnapshot;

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
pub struct MetalBufferSnap {
    pub handle: u64,
    pub client_id: u32,
    pub shm_offset: u64,
    pub aligned_len: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalLibrarySnap {
    pub handle: u64,
    pub client_id: u32,
    pub byte_len: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalFunctionSnap {
    pub handle: u64,
    pub client_id: u32,
    pub function_type: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalPipelineSnap {
    pub handle: u64,
    pub client_id: u32,
    pub max_total_threads: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalQueueSnap {
    pub handle: u64,
    pub client_id: u32,
    pub submitted_seq: u64,
    pub completed_seq: u64,
    pub gpu_start_ns: u64,
    pub gpu_end_ns: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalTextureSnap {
    pub handle: u64,
    pub client_id: u32,
    pub storage_mode: u32,
    pub is_swapchain: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalClientObjSnap {
    pub handle: u64,
    pub client_id: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalSwapSlotSnap {
    pub tex_handle: u64,
    pub drawable_id: u64,
    pub acquired: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalSurfaceSnap {
    pub handle: u64,
    pub client_id: u32,
    pub width: u32,
    pub height: u32,
    pub pixel_format: u32,
    pub drawable_count: u32,
    pub framebuffer_only: bool,
    pub display_sync: bool,
    pub next_drawable_id: u64,
    pub cursor: u32,
    pub slots: Vec<MetalSwapSlotSnap>,
}

/// Complete live VirtIO-Metal device state, BAR4 SHM non-zero 4 KiB pages,
/// and opaque host WebGPU checkpoint blob for live GPU snapshot and fork.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtioMetalLiveSnapshot {
    pub next_handle: u64,
    pub next_client_gen: u64,
    pub clients: Vec<(u32, u64)>,
    pub buffers: Vec<MetalBufferSnap>,
    pub libraries: Vec<MetalLibrarySnap>,
    pub functions: Vec<MetalFunctionSnap>,
    pub pipelines: Vec<MetalPipelineSnap>,
    pub queues: Vec<MetalQueueSnap>,
    pub textures: Vec<MetalTextureSnap>,
    pub samplers: Vec<MetalClientObjSnap>,
    pub depth_stencils: Vec<MetalClientObjSnap>,
    pub render_pipelines: Vec<MetalClientObjSnap>,
    pub surfaces: Vec<MetalSurfaceSnap>,
    pub shm_pages: Vec<(u32, [u8; 4096])>,
    pub host_state: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtioMetalSnapshot {
    pub shm_size: u64,
    pub live: Option<Box<VirtioMetalLiveSnapshot>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VirtioDeviceSnapshot {
    Blk(VirtioBlkSnapshot),
    Net(VirtioNetSnapshot),
    Metal(VirtioMetalSnapshot),
    Rng(VirtioRngSnapshot),
    Input(VirtioInputSnapshot),
}

pub trait VirtioDevice: Send {
    fn pci_device_id(&self) -> u16;
    fn pci_subsystem_id(&self) -> u16;
    fn pci_class_code(&self) -> u32;
    fn features(&self) -> u64;
    fn queue_max_sizes(&self) -> &[u16];
    fn read_config(&self, offset: u64, data: &mut [u8]);
    fn write_config(&mut self, _offset: u64, _data: &[u8]) {}
    fn process_queue(
        &mut self,
        queue_index: u16,
        queue: &mut VirtQueue,
        mem: &mut GuestRam,
    ) -> QueueOutcome;
    fn reset(&mut self) {}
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
    fn has_wisp_tx(&self) -> bool {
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
    fn set_metal_host_checkpoint(&mut self, _blob: Vec<u8>) {}
    fn metal_push_input_events(&mut self, _raw_events: &[u8]) -> u32 {
        0
    }
    fn push_virtio_input_events(&mut self, _profile: u8, _events: &[VirtioInputEvent]) -> bool {
        false
    }
    fn metal_set_input_caps(&mut self, _tier: u32, _source_max_hz: u32, _cap_flags: u32) {}
    fn metal_clear_input_queue(&mut self) {}
}
