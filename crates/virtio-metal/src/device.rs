//! Modern VirtIO-PCI Metal device implementing `kido_devices::virtio::VirtioDevice`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use kido_devices::memory::GuestRam;
use kido_devices::pci::{SharedMemoryRegion, SHM_PAGE_ALIGN};
use kido_devices::virtio::queue::{QueueError, VirtQueue};
use kido_devices::virtio::{
    QueueOutcome, VirtioDevice, VirtioDeviceSnapshot, VirtioMetalSnapshot, VIRTIO_F_VERSION_1,
    VIRTIO_RING_F_INDIRECT_DESC,
};

use crate::backend::{
    CommitTiming, CompileSourceRequest, DeviceCaps, FunctionConstant, MetalBackend,
    UnavailableMetalBackend,
};
use crate::graphics_proto::{
    validate_depth_stencil_desc, validate_sampler_desc, validate_texture_desc,
    KmtlDepthStencilDesc, KmtlRenderPipelineDesc, KmtlSamplerDesc, KmtlTexRegionReq,
    KmtlTextureDesc, KMTL_FN_TYPE_FRAGMENT, KMTL_FN_TYPE_KERNEL, KMTL_FN_TYPE_VERTEX,
    KMTL_MAX_DEPTH_STENCILS_PER_CLIENT, KMTL_MAX_RENDER_PSOS_PER_CLIENT,
    KMTL_MAX_SAMPLERS_PER_CLIENT, KMTL_MAX_TEXTURES_PER_CLIENT, KMTL_TEX_DESC_FLAG_VIEW,
};
use crate::proto::{
    align_up_u64, align_up_usize, KmtlCmd, KmtlCompileOpts, KmtlDeviceConfig, KmtlDeviceInfo,
    KmtlFuncConst, KmtlFunctionReq, KmtlMacro, KmtlOpcode, KmtlReqHdr, KmtlRespHdr, KmtlStatus,
    KMTL_COMMIT_WAIT_COMPLETED, KMTL_COMMIT_WAIT_SCHEDULED, KMTL_DEV_CFG_LEN, KMTL_FEAT_GRAPHICS,
    KMTL_MAGIC, KMTL_MAX_BUFFERS_PER_CLIENT, KMTL_MAX_BUFFER_SLOTS, KMTL_MAX_CLIENTS,
    KMTL_MAX_CMD_PAYLOAD, KMTL_MAX_DISPATCHES_PER_COMMIT, KMTL_MAX_FNS_PER_CLIENT,
    KMTL_MAX_FUNC_CONSTANTS, KMTL_MAX_IN_PAYLOAD, KMTL_MAX_LIBS_PER_CLIENT,
    KMTL_MAX_LIB_BINARY_BYTES, KMTL_MAX_LIB_SOURCE_BYTES, KMTL_MAX_MACROS, KMTL_MAX_OUT_PAYLOAD,
    KMTL_MAX_PSOS_PER_CLIENT, KMTL_MAX_QUEUES_PER_CLIENT, KMTL_PCI_CLASS_CODE,
    KMTL_PCI_DEVICE_ID, KMTL_PROTO_VERSION, KMTL_REQ_HDR_LEN, KMTL_RESP_HDR_LEN,
    KMTL_VIRTIO_DEVICE_ID,
};
use crate::shm_alloc::ShmAllocator;

const QUEUE_MAX_SIZE: u16 = 128;
const MAX_ASYNC_INFLIGHT: usize = 64;
const MAX_TOTAL_LIB_BYTES: usize = 64 * 1024 * 1024;
const MAX_LIB_BYTES_PER_CLIENT: usize = 32 * 1024 * 1024;
const MAX_MACRO_KEY_LEN: usize = 128;
const MAX_MACRO_VAL_LEN: usize = 4096;
const MAX_FUNC_NAME_LEN: usize = 256;
const MAX_CREATE_FUNC_PAYLOAD: usize = 64 * 1024;
const MAX_CREATE_LIB_SRC_PAYLOAD: usize = KMTL_MAX_LIB_SOURCE_BYTES + 4 * 1024 * 1024;
const MAX_CREATE_RENDER_PSO_PAYLOAD: usize = 65536;

/// Binary host-delegated operation opcodes sent from Wasm `VirtioMetal` to browser WebGPU worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum HostMetalOp {
    CreateBuffer = 1,
    DestroyBuffer = 2,
    CreateLibraryData = 3,
    DestroyLibrary = 4,
    CreateFunction = 5,
    DestroyFunction = 6,
    CreateComputePipeline = 7,
    DestroyPipeline = 8,
    Commit = 9,
    WaitQueue = 10,
    ClientClose = 11,
    // Stage G1 graphics host operations.
    CreateTexture = 12,
    DestroyTexture = 13,
    TextureReplaceRegion = 14,
    TextureGetBytes = 15,
    CreateSampler = 16,
    DestroySampler = 17,
    CreateDepthStencil = 18,
    DestroyDepthStencil = 19,
    CreateRenderPipeline = 20,
    DestroyRenderPipeline = 21,
    CreateLibrarySource = 22,
}

#[derive(Debug, Clone, Copy)]
struct BufferMeta {
    client_id: u32,
    shm_offset: u64,
    aligned_len: u64,
}

#[derive(Debug, Clone, Copy)]
struct LibraryMeta {
    client_id: u32,
    byte_len: usize,
}

#[derive(Debug, Clone, Copy)]
struct FunctionMeta {
    client_id: u32,
    function_type: u32,
}

#[derive(Debug, Clone, Copy)]
struct PipelineMeta {
    client_id: u32,
    max_total_threads: u32,
}

#[derive(Debug, Clone, Copy)]
struct TextureMeta {
    client_id: u32,
    storage_mode: u32,
}

#[derive(Debug, Clone, Copy)]
struct ClientObjMeta {
    client_id: u32,
}

#[derive(Debug, Clone, Copy)]
struct QueueMeta {
    client_id: u32,
    submitted_seq: u64,
    completed_seq: u64,
    last_timing: CommitTiming,
}

enum PendingMetalAction {
    CreateBuffer {
        client_id: u32,
        session_gen: u64,
        handle: u64,
        shm_offset: u64,
        aligned_len: u64,
    },
    DestroyBuffer {
        client_id: u32,
        shm_offset: u64,
        aligned_len: u64,
    },
    CreateLibraryData {
        client_id: u32,
        session_gen: u64,
        handle: u64,
        byte_len: usize,
    },
    DestroyLibrary {
        client_id: u32,
    },
    CreateFunction {
        client_id: u32,
        session_gen: u64,
        handle: u64,
    },
    DestroyFunction {
        client_id: u32,
    },
    CreateComputePipeline {
        client_id: u32,
        session_gen: u64,
        handle: u64,
    },
    DestroyPipeline {
        client_id: u32,
    },
    CreateTexture {
        client_id: u32,
        session_gen: u64,
        handle: u64,
        storage_mode: u32,
    },
    DestroyTexture {
        client_id: u32,
    },
    TextureReplaceRegion {
        client_id: u32,
    },
    TextureGetBytes {
        client_id: u32,
    },
    CreateSampler {
        client_id: u32,
        session_gen: u64,
        handle: u64,
    },
    DestroySampler {
        client_id: u32,
    },
    CreateDepthStencil {
        client_id: u32,
        session_gen: u64,
        handle: u64,
    },
    DestroyDepthStencil {
        client_id: u32,
    },
    CreateRenderPipeline {
        client_id: u32,
        session_gen: u64,
        handle: u64,
    },
    DestroyRenderPipeline {
        client_id: u32,
    },
    Commit {
        client_id: u32,
        session_gen: u64,
        queue_handle: u64,
        seq: u64,
        wait_completed: bool,
    },
    WaitQueue {
        client_id: u32,
        session_gen: u64,
        queue_handle: u64,
        target_seq: u64,
    },
    DestroyQueue {
        client_id: u32,
    },
    ClientClose {
        client_id: u32,
        shm_spans: Vec<(u64, u64)>,
        reopen_client_id: Option<u32>,
    },
}

impl PendingMetalAction {
    fn client_id(&self) -> u32 {
        match *self {
            Self::CreateBuffer { client_id, .. }
            | Self::DestroyBuffer { client_id, .. }
            | Self::CreateLibraryData { client_id, .. }
            | Self::DestroyLibrary { client_id }
            | Self::CreateFunction { client_id, .. }
            | Self::DestroyFunction { client_id }
            | Self::CreateComputePipeline { client_id, .. }
            | Self::DestroyPipeline { client_id }
            | Self::CreateTexture { client_id, .. }
            | Self::DestroyTexture { client_id }
            | Self::TextureReplaceRegion { client_id }
            | Self::TextureGetBytes { client_id }
            | Self::CreateSampler { client_id, .. }
            | Self::DestroySampler { client_id }
            | Self::CreateDepthStencil { client_id, .. }
            | Self::DestroyDepthStencil { client_id }
            | Self::CreateRenderPipeline { client_id, .. }
            | Self::DestroyRenderPipeline { client_id }
            | Self::Commit { client_id, .. }
            | Self::WaitQueue { client_id, .. }
            | Self::DestroyQueue { client_id }
            | Self::ClientClose { client_id, .. } => client_id,
        }
    }
}

struct InFlightMetalJob {
    reset_gen: u64,
    head_index: u16,
    out_segs: Vec<(u64, u32)>,
    out_cap: usize,
    action: PendingMetalAction,
}

struct CompletedMetalResp {
    head_index: u16,
    out_segs: Vec<(u64, u32)>,
    bytes: Vec<u8>,
}

struct AsyncHostState {
    next_req_id: u64,
    reset_gen: u64,
    pending_to_host: VecDeque<Vec<u8>>,
    in_flight: BTreeMap<u64, InFlightMetalJob>,
    completed: VecDeque<CompletedMetalResp>,
}

impl AsyncHostState {
    fn new() -> Self {
        Self {
            next_req_id: 1,
            reset_gen: 1,
            pending_to_host: VecDeque::new(),
            in_flight: BTreeMap::new(),
            completed: VecDeque::new(),
        }
    }

    fn alloc_req_id(&mut self) -> u64 {
        let id = self.next_req_id;
        self.next_req_id = self.next_req_id.wrapping_add(1).max(1);
        id
    }
}

enum MetalMode {
    Sync(Box<dyn MetalBackend>),
    AsyncHost(AsyncHostState),
}

enum AsyncDispatchOutcome {
    Immediate(KmtlRespHdr, Vec<u8>),
    Deferred,
}

fn encode_host_hdr(req_id: u64, op: HostMetalOp, handle: u64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(64);
    buf.extend_from_slice(&req_id.to_le_bytes());
    buf.extend_from_slice(&(op as u32).to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&handle.to_le_bytes());
    buf
}

fn normalize_caps(mut caps: DeviceCaps, shm_size: u64) -> (DeviceCaps, [u8; KMTL_DEV_CFG_LEN]) {
    caps.host_page_size = caps.host_page_size.max(16384);
    caps.max_buffer_length = caps
        .max_buffer_length
        .min(shm_size)
        .max(16384)
        .min(shm_size);
    caps.recommended_max_working_set_size = caps.recommended_max_working_set_size.min(shm_size);
    caps.min_buffer_offset_alignment = caps.min_buffer_offset_alignment.max(1);
    caps.max_threads_per_threadgroup[0] = caps.max_threads_per_threadgroup[0].max(1);
    caps.max_threads_per_threadgroup[1] = caps.max_threads_per_threadgroup[1].max(1);
    caps.max_threads_per_threadgroup[2] = caps.max_threads_per_threadgroup[2].max(1);
    caps.subgroup_size = caps.subgroup_size.clamp(1, 128);
    caps.max_workgroups_per_dimension = caps.max_workgroups_per_dimension.max(1);

    let cfg = KmtlDeviceConfig {
        magic: KMTL_MAGIC,
        version: KMTL_PROTO_VERSION,
        host_page_size: caps.host_page_size,
        flags: caps.flags,
        max_buffer_length: caps.max_buffer_length,
        recommended_max_working_set_size: caps.recommended_max_working_set_size,
        shm_aperture_bytes: shm_size,
        max_threads_per_threadgroup: caps.max_threads_per_threadgroup,
        max_threadgroup_memory_length: caps.max_threadgroup_memory_length,
        registry_id: caps.registry_id,
    };
    (caps, cfg.encode())
}

/// Platform-agnostic VirtIO-PCI Metal device backed by a 64-bit SHM region and a
/// synchronous `MetalBackend` or async host-delegated WebGPU queue.
pub struct VirtioMetal {
    dev_config: [u8; KMTL_DEV_CFG_LEN],
    caps: DeviceCaps,
    shm: Option<SharedMemoryRegion>,
    shm_size: u64,
    shm_alloc: ShmAllocator,
    mode: MetalMode,
    next_handle: u64,
    next_client_gen: u64,
    total_lib_bytes: usize,
    pending_lib_bytes: usize,
    clients: BTreeMap<u32, u64>,
    closing_clients: BTreeSet<u32>,
    buffers: BTreeMap<u64, BufferMeta>,
    libraries: BTreeMap<u64, LibraryMeta>,
    functions: BTreeMap<u64, FunctionMeta>,
    pipelines: BTreeMap<u64, PipelineMeta>,
    queues: BTreeMap<u64, QueueMeta>,
    textures: BTreeMap<u64, TextureMeta>,
    samplers: BTreeMap<u64, ClientObjMeta>,
    depth_stencils: BTreeMap<u64, ClientObjMeta>,
    render_pipelines: BTreeMap<u64, ClientObjMeta>,
}

impl VirtioMetal {
    pub fn new(shm: SharedMemoryRegion, backend: Box<dyn MetalBackend>) -> Self {
        let shm_size = shm.size();
        let (caps, dev_config) = normalize_caps(backend.caps(), shm_size);
        Self {
            dev_config,
            caps,
            shm_alloc: ShmAllocator::new(shm_size),
            shm: Some(shm),
            shm_size,
            mode: MetalMode::Sync(backend),
            next_handle: 1,
            next_client_gen: 1,
            total_lib_bytes: 0,
            pending_lib_bytes: 0,
            clients: BTreeMap::new(),
            closing_clients: BTreeSet::new(),
            buffers: BTreeMap::new(),
            libraries: BTreeMap::new(),
            functions: BTreeMap::new(),
            pipelines: BTreeMap::new(),
            queues: BTreeMap::new(),
            textures: BTreeMap::new(),
            samplers: BTreeMap::new(),
            depth_stencils: BTreeMap::new(),
            render_pipelines: BTreeMap::new(),
        }
    }

    /// Create a VirtIO-Metal device using the async host-delegated completion queue
    /// (designed for browser WebGPU `navigator.gpu` without Asyncify).
    pub fn new_async(shm: SharedMemoryRegion, caps: DeviceCaps) -> Self {
        let shm_size = shm.size();
        let (caps, dev_config) = normalize_caps(caps, shm_size);
        Self {
            dev_config,
            caps,
            shm_alloc: ShmAllocator::new(shm_size),
            shm: Some(shm),
            shm_size,
            mode: MetalMode::AsyncHost(AsyncHostState::new()),
            next_handle: 1,
            next_client_gen: 1,
            total_lib_bytes: 0,
            pending_lib_bytes: 0,
            clients: BTreeMap::new(),
            closing_clients: BTreeSet::new(),
            buffers: BTreeMap::new(),
            libraries: BTreeMap::new(),
            functions: BTreeMap::new(),
            pipelines: BTreeMap::new(),
            queues: BTreeMap::new(),
            textures: BTreeMap::new(),
            samplers: BTreeMap::new(),
            depth_stencils: BTreeMap::new(),
            render_pipelines: BTreeMap::new(),
        }
    }

    /// Create a zero-SHM-allocation unavailable VirtIO-Metal stub for restoring
    /// Metal snapshots in environments without WebGPU.
    pub fn new_unavailable(shm_size: u64, reason: impl Into<String>) -> Result<Self, String> {
        if shm_size == 0 || (shm_size & (SHM_PAGE_ALIGN - 1)) != 0 {
            return Err(format!(
                "SHM size {shm_size:#x} must be non-zero and 16 KiB aligned"
            ));
        }
        let backend = UnavailableMetalBackend::new(reason);
        let (caps, dev_config) = normalize_caps(backend.caps(), shm_size);
        Ok(Self {
            dev_config,
            caps,
            shm_alloc: ShmAllocator::new(shm_size),
            shm: None,
            shm_size,
            mode: MetalMode::Sync(Box::new(backend)),
            next_handle: 1,
            next_client_gen: 1,
            total_lib_bytes: 0,
            pending_lib_bytes: 0,
            clients: BTreeMap::new(),
            closing_clients: BTreeSet::new(),
            buffers: BTreeMap::new(),
            libraries: BTreeMap::new(),
            functions: BTreeMap::new(),
            pipelines: BTreeMap::new(),
            queues: BTreeMap::new(),
            textures: BTreeMap::new(),
            samplers: BTreeMap::new(),
            depth_stencils: BTreeMap::new(),
            render_pipelines: BTreeMap::new(),
        })
    }

    fn alloc_client_gen(&mut self) -> u64 {
        let gen = self.next_client_gen;
        self.next_client_gen = self.next_client_gen.wrapping_add(1).max(1);
        gen
    }

    pub fn shm(&self) -> &SharedMemoryRegion {
        self.shm
            .as_ref()
            .expect("unavailable VirtioMetal has no backing SHM region")
    }

    pub fn shm_opt(&self) -> Option<&SharedMemoryRegion> {
        self.shm.as_ref()
    }

    pub fn shm_size(&self) -> u64 {
        self.shm_size
    }

    pub fn backend(&self) -> Option<&dyn MetalBackend> {
        match self.mode {
            MetalMode::Sync(ref b) => Some(&**b),
            MetalMode::AsyncHost(_) => None,
        }
    }

    pub fn backend_mut(&mut self) -> Option<&mut dyn MetalBackend> {
        match self.mode {
            MetalMode::Sync(ref mut b) => Some(&mut **b),
            MetalMode::AsyncHost(_) => None,
        }
    }

    /// Check whether this VirtIO-Metal device is completely idle and safe to snapshot.
    pub fn check_idle_for_snapshot(&self) -> Result<(), String> {
        if !self.clients.is_empty() || !self.closing_clients.is_empty() {
            return Err(format!(
                "cannot snapshot VirtIO-Metal with {} active client(s)",
                self.clients.len().saturating_add(self.closing_clients.len())
            ));
        }
        if !self.buffers.is_empty()
            || !self.libraries.is_empty()
            || !self.functions.is_empty()
            || !self.pipelines.is_empty()
            || !self.queues.is_empty()
            || !self.textures.is_empty()
            || !self.samplers.is_empty()
            || !self.depth_stencils.is_empty()
            || !self.render_pipelines.is_empty()
            || self.shm_alloc.used_bytes() != 0
            || self.total_lib_bytes != 0
            || self.pending_lib_bytes != 0
        {
            return Err("cannot snapshot VirtIO-Metal with live GPU resources".to_string());
        }
        if let MetalMode::AsyncHost(ref a) = self.mode {
            if !a.pending_to_host.is_empty()
                || !a.in_flight.is_empty()
                || !a.completed.is_empty()
            {
                return Err(
                    "cannot snapshot VirtIO-Metal with pending async GPU requests".to_string(),
                );
            }
        }
        if let Some(ref shm) = self.shm {
            if !shm.is_all_zero() {
                return Err(
                    "cannot snapshot VirtIO-Metal while SHM aperture contains non-zero data"
                        .to_string(),
                );
            }
        }
        Ok(())
    }

    fn peek_handle(&self) -> Result<u64, (KmtlStatus, &'static str)> {
        if self.next_handle > u32::MAX as u64 {
            return Err((KmtlStatus::ErrNomem, "handle space exhausted"));
        }
        Ok(self.next_handle)
    }

    fn commit_handle(&mut self) {
        self.next_handle = self.next_handle.saturating_add(1);
    }

    fn drain_client_queues(&mut self, client_id: u32) {
        let Some(ref shm) = self.shm else {
            return;
        };
        let MetalMode::Sync(ref mut backend) = self.mode else {
            return;
        };
        let pending: Vec<(u64, u64)> = self
            .queues
            .iter()
            .filter(|(_, m)| m.client_id == client_id && m.completed_seq < m.submitted_seq)
            .map(|(&h, m)| (h, m.submitted_seq))
            .collect();
        for (qh, seq) in pending {
            if let Ok(t) = backend.wait_queue(qh, seq, shm) {
                if let Some(q) = self.queues.get_mut(&qh) {
                    q.completed_seq = seq;
                    q.last_timing = t;
                }
            }
        }
    }

    fn zero_shm_span(&self, offset: u64, aligned_len: u64) {
        if let Some(ref shm) = self.shm {
            if let Ok(len) = usize::try_from(aligned_len) {
                let _ = shm.fill_bytes(offset, len, 0);
            }
        }
    }

    fn close_client(&mut self, client_id: u32) {
        self.drain_client_queues(client_id);
        self.clients.remove(&client_id);

        let q_handles: Vec<u64> = self
            .queues
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        for h in q_handles {
            self.queues.remove(&h);
        }

        let p_handles: Vec<u64> = self
            .pipelines
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        for h in p_handles {
            self.pipelines.remove(&h);
            if let MetalMode::Sync(ref mut backend) = self.mode {
                backend.destroy_pipeline(h);
            }
        }

        let f_handles: Vec<u64> = self
            .functions
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        for h in f_handles {
            self.functions.remove(&h);
            if let MetalMode::Sync(ref mut backend) = self.mode {
                backend.destroy_function(h);
            }
        }

        let l_handles: Vec<u64> = self
            .libraries
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        for h in l_handles {
            if let Some(meta) = self.libraries.remove(&h) {
                self.total_lib_bytes = self.total_lib_bytes.saturating_sub(meta.byte_len);
                if let MetalMode::Sync(ref mut backend) = self.mode {
                    backend.destroy_library(h);
                }
            }
        }

        let rp_handles: Vec<u64> = self
            .render_pipelines
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        for h in rp_handles {
            self.render_pipelines.remove(&h);
            if let MetalMode::Sync(ref mut backend) = self.mode {
                backend.destroy_render_pipeline(h);
            }
        }

        let ds_handles: Vec<u64> = self
            .depth_stencils
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        for h in ds_handles {
            self.depth_stencils.remove(&h);
            if let MetalMode::Sync(ref mut backend) = self.mode {
                backend.destroy_depth_stencil(h);
            }
        }

        let s_handles: Vec<u64> = self
            .samplers
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        for h in s_handles {
            self.samplers.remove(&h);
            if let MetalMode::Sync(ref mut backend) = self.mode {
                backend.destroy_sampler(h);
            }
        }

        let t_handles: Vec<u64> = self
            .textures
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        for h in t_handles {
            self.textures.remove(&h);
            if let MetalMode::Sync(ref mut backend) = self.mode {
                backend.destroy_texture(h);
            }
        }

        let b_handles: Vec<u64> = self
            .buffers
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        for h in b_handles {
            if let Some(meta) = self.buffers.remove(&h) {
                self.zero_shm_span(meta.shm_offset, meta.aligned_len);
                self.shm_alloc.free(meta.shm_offset, meta.aligned_len);
                if let MetalMode::Sync(ref mut backend) = self.mode {
                    backend.destroy_buffer(h);
                }
            }
        }
    }

    fn encode_names(names: &[String], out_cap: usize) -> Vec<u8> {
        let cap = out_cap.min(KMTL_MAX_OUT_PAYLOAD);
        let mut out = Vec::new();
        for name in names {
            let need = name.len() + 1;
            if name.is_empty() || out.len().saturating_add(need) > cap {
                break;
            }
            out.extend_from_slice(name.as_bytes());
            out.push(0);
        }
        out
    }

    fn err_response(status: KmtlStatus, msg: &str, out_cap: usize) -> (KmtlRespHdr, Vec<u8>) {
        let cap = out_cap.min(KMTL_MAX_OUT_PAYLOAD);
        let bytes = msg.as_bytes();
        let take = bytes.len().min(cap);
        (KmtlRespHdr::err(status, take as u32), bytes[..take].to_vec())
    }

    fn ok_response(
        handle: u64,
        arg0: u64,
        arg1: u64,
        mut extra: Vec<u8>,
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        let cap = out_cap.min(KMTL_MAX_OUT_PAYLOAD);
        if extra.len() > cap {
            extra.truncate(cap);
        }
        (
            KmtlRespHdr::ok(handle, arg0, arg1, extra.len() as u32),
            extra,
        )
    }

    /// Dispatch a single decoded `kmtl_proto` RPC request (synchronous mode only).
    pub fn handle_rpc(
        &mut self,
        req: &KmtlReqHdr,
        in_payload: &[u8],
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        if matches!(self.mode, MetalMode::AsyncHost(_)) {
            return Self::err_response(
                KmtlStatus::ErrIo,
                "async host mode must dispatch via VQ0",
                out_cap,
            );
        }
        if req.magic != KMTL_MAGIC || req.version != KMTL_PROTO_VERSION {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "bad magic or protocol version",
                out_cap,
            );
        }
        let Some(op) = KmtlOpcode::from_u32(req.opcode) else {
            return Self::err_response(KmtlStatus::ErrUnsupp, "unsupported opcode", out_cap);
        };

        match op {
            KmtlOpcode::GetDeviceInfo => {
                let info = KmtlDeviceInfo {
                    name: self.caps.name.clone(),
                    registry_id: self.caps.registry_id,
                    max_buffer_length: self.caps.max_buffer_length,
                    recommended_max_working_set_size: self.caps.recommended_max_working_set_size,
                    shm_aperture_bytes: self.shm_size,
                    gpu_family_mask: self.caps.gpu_family_mask,
                    max_threads_per_threadgroup: self.caps.max_threads_per_threadgroup,
                    max_threadgroup_memory_length: self.caps.max_threadgroup_memory_length,
                    host_page_size: self.caps.host_page_size,
                    flags: self.caps.flags,
                };
                Self::ok_response(0, 0, 0, info.encode().to_vec(), out_cap)
            }

            KmtlOpcode::ClientOpen => {
                if req.client_id == 0 {
                    return Self::err_response(
                        KmtlStatus::ErrInval,
                        "client_id must be non-zero",
                        out_cap,
                    );
                }
                if let MetalMode::Sync(ref mut backend) = self.mode {
                    if let Err(e) = backend.client_open(req.client_id) {
                        return Self::err_response(e.status, &e.message, out_cap);
                    }
                }
                if self.clients.contains_key(&req.client_id) {
                    self.close_client(req.client_id);
                }
                if self.clients.len() >= KMTL_MAX_CLIENTS {
                    return Self::err_response(
                        KmtlStatus::ErrNomem,
                        "client limit reached",
                        out_cap,
                    );
                }
                let gen = self.alloc_client_gen();
                self.clients.insert(req.client_id, gen);
                Self::ok_response(0, 0, 0, Vec::new(), out_cap)
            }

            KmtlOpcode::ClientClose => {
                self.close_client(req.client_id);
                Self::ok_response(0, 0, 0, Vec::new(), out_cap)
            }

            KmtlOpcode::CreateBuffer => self.handle_create_buffer(req, out_cap),
            KmtlOpcode::DestroyBuffer => self.handle_destroy_buffer(req, out_cap),
            KmtlOpcode::CreateLibrarySource => {
                self.handle_create_library_source(req, in_payload, out_cap)
            }
            KmtlOpcode::CreateLibraryData => {
                self.handle_create_library_data(req, in_payload, out_cap)
            }
            KmtlOpcode::DestroyLibrary => self.handle_destroy_library(req, out_cap),
            KmtlOpcode::CreateFunction => self.handle_create_function(req, in_payload, out_cap),
            KmtlOpcode::DestroyFunction => self.handle_destroy_function(req, out_cap),
            KmtlOpcode::CreateComputePipeline => self.handle_create_pipeline(req, out_cap),
            KmtlOpcode::DestroyPipeline => self.handle_destroy_pipeline(req, out_cap),
            KmtlOpcode::CreateQueue => self.handle_create_queue(req, out_cap),
            KmtlOpcode::DestroyQueue => self.handle_destroy_queue(req, out_cap),
            KmtlOpcode::CommitCommandBuffer => {
                self.handle_commit(req, in_payload, out_cap)
            }
            KmtlOpcode::WaitQueue => self.handle_wait_queue(req, out_cap),
            KmtlOpcode::CreateTexture
            | KmtlOpcode::DestroyTexture
            | KmtlOpcode::TextureReplaceRegion
            | KmtlOpcode::TextureGetBytes
            | KmtlOpcode::CreateSampler
            | KmtlOpcode::DestroySampler
            | KmtlOpcode::CreateDepthStencil
            | KmtlOpcode::DestroyDepthStencil
            | KmtlOpcode::CreateRenderPipeline
            | KmtlOpcode::DestroyRenderPipeline => {
                if (self.caps.flags & KMTL_FEAT_GRAPHICS) == 0 {
                    return Self::err_response(
                        KmtlStatus::ErrUnsupp,
                        "graphics opcodes disabled on compute-only GPU",
                        out_cap,
                    );
                }
                match op {
                    KmtlOpcode::CreateTexture => {
                        self.handle_create_texture(req, in_payload, out_cap)
                    }
                    KmtlOpcode::DestroyTexture => self.handle_destroy_texture(req, out_cap),
                    KmtlOpcode::TextureReplaceRegion => {
                        self.handle_texture_replace_region(req, in_payload, out_cap)
                    }
                    KmtlOpcode::TextureGetBytes => {
                        self.handle_texture_get_bytes(req, in_payload, out_cap)
                    }
                    KmtlOpcode::CreateSampler => {
                        self.handle_create_sampler(req, in_payload, out_cap)
                    }
                    KmtlOpcode::DestroySampler => self.handle_destroy_sampler(req, out_cap),
                    KmtlOpcode::CreateDepthStencil => {
                        self.handle_create_depth_stencil(req, in_payload, out_cap)
                    }
                    KmtlOpcode::DestroyDepthStencil => {
                        self.handle_destroy_depth_stencil(req, out_cap)
                    }
                    KmtlOpcode::CreateRenderPipeline => {
                        self.handle_create_render_pipeline(req, in_payload, out_cap)
                    }
                    KmtlOpcode::DestroyRenderPipeline => {
                        self.handle_destroy_render_pipeline(req, out_cap)
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    fn handle_create_buffer(
        &mut self,
        req: &KmtlReqHdr,
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        if !self.clients.contains_key(&req.client_id) {
            return Self::err_response(KmtlStatus::ErrPerm, "unknown client", out_cap);
        }
        let client_bufs = self
            .buffers
            .values()
            .filter(|b| b.client_id == req.client_id)
            .count();
        if client_bufs >= KMTL_MAX_BUFFERS_PER_CLIENT {
            return Self::err_response(KmtlStatus::ErrNomem, "buffer limit reached", out_cap);
        }
        let req_len = if req.arg0 == 0 { 1 } else { req.arg0 };
        let Some(aligned_len) = align_up_u64(req_len, self.caps.host_page_size as u64) else {
            return Self::err_response(KmtlStatus::ErrNomem, "buffer size overflow", out_cap);
        };
        if aligned_len == 0
            || aligned_len > self.shm_size
            || aligned_len > self.caps.max_buffer_length
        {
            return Self::err_response(
                KmtlStatus::ErrNomem,
                "buffer exceeds GPU memory limit",
                out_cap,
            );
        }
        let Some(ref shm) = self.shm else {
            return Self::err_response(
                KmtlStatus::ErrUnsupp,
                "GPU SHM unavailable",
                out_cap,
            );
        };
        let Some(shm_off) = self.shm_alloc.alloc(aligned_len) else {
            return Self::err_response(
                KmtlStatus::ErrNospc,
                "GPU SHM aperture full or fragmented",
                out_cap,
            );
        };
        let Ok(zero_len) = usize::try_from(aligned_len) else {
            self.shm_alloc.free(shm_off, aligned_len);
            return Self::err_response(KmtlStatus::ErrNomem, "buffer size overflow", out_cap);
        };
        if shm.fill_bytes(shm_off, zero_len, 0).is_err() {
            self.shm_alloc.free(shm_off, aligned_len);
            return Self::err_response(KmtlStatus::ErrIo, "SHM zeroing failed", out_cap);
        }
        let handle = match self.peek_handle() {
            Ok(h) => h,
            Err((st, msg)) => {
                self.shm_alloc.free(shm_off, aligned_len);
                return Self::err_response(st, msg, out_cap);
            }
        };
        let MetalMode::Sync(ref mut backend) = self.mode else {
            self.shm_alloc.free(shm_off, aligned_len);
            return Self::err_response(KmtlStatus::ErrIo, "async mode requires VQ0", out_cap);
        };
        if let Err(e) = backend.create_buffer(handle, shm_off, aligned_len, req_len) {
            self.shm_alloc.free(shm_off, aligned_len);
            return Self::err_response(e.status, &e.message, out_cap);
        }
        self.commit_handle();
        self.buffers.insert(
            handle,
            BufferMeta {
                client_id: req.client_id,
                shm_offset: shm_off,
                aligned_len,
            },
        );
        Self::ok_response(handle, shm_off, aligned_len, Vec::new(), out_cap)
    }

    fn handle_destroy_buffer(
        &mut self,
        req: &KmtlReqHdr,
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        let Some(&meta) = self.buffers.get(&req.handle) else {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown buffer handle", out_cap);
        };
        if meta.client_id != req.client_id {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown buffer handle", out_cap);
        }
        // Drain pending async work for this client before zeroing and releasing SHM.
        self.drain_client_queues(req.client_id);
        self.buffers.remove(&req.handle);
        self.zero_shm_span(meta.shm_offset, meta.aligned_len);
        self.shm_alloc.free(meta.shm_offset, meta.aligned_len);
        if let MetalMode::Sync(ref mut backend) = self.mode {
            backend.destroy_buffer(req.handle);
        }
        Self::ok_response(0, 0, 0, Vec::new(), out_cap)
    }

    fn handle_create_library_source(
        &mut self,
        req: &KmtlReqHdr,
        in_payload: &[u8],
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        if !self.clients.contains_key(&req.client_id) {
            return Self::err_response(KmtlStatus::ErrPerm, "unknown client", out_cap);
        }
        let client_libs = self
            .libraries
            .values()
            .filter(|l| l.client_id == req.client_id)
            .count();
        if client_libs >= KMTL_MAX_LIBS_PER_CLIENT {
            return Self::err_response(KmtlStatus::ErrNomem, "library limit reached", out_cap);
        }
        let Some(opts) = KmtlCompileOpts::decode(in_payload) else {
            return Self::err_response(KmtlStatus::ErrInval, "truncated compile options", out_cap);
        };
        let mut pos = KmtlCompileOpts::WIRE_LEN;
        let src_len = opts.source_len as usize;
        if src_len == 0
            || src_len > in_payload.len().saturating_sub(pos)
            || src_len > KMTL_MAX_LIB_SOURCE_BYTES
            || opts.num_macros > KMTL_MAX_MACROS
        {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "malformed or oversized compile options",
                out_cap,
            );
        }
        if self.total_lib_bytes > MAX_TOTAL_LIB_BYTES.saturating_sub(src_len) {
            return Self::err_response(KmtlStatus::ErrNomem, "library quota exhausted", out_cap);
        }
        let src_bytes = &in_payload[pos..pos + src_len];
        if src_bytes.contains(&0) {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "embedded NUL byte in MSL source",
                out_cap,
            );
        }
        let Ok(source) = std::str::from_utf8(src_bytes) else {
            return Self::err_response(KmtlStatus::ErrInval, "MSL source is not UTF-8", out_cap);
        };
        pos += src_len;

        let mut macros = Vec::with_capacity(opts.num_macros as usize);
        let mut macro_bytes = 0usize;
        for _ in 0..opts.num_macros {
            if in_payload.len().saturating_sub(pos) < 8 {
                return Self::err_response(KmtlStatus::ErrInval, "truncated macro header", out_cap);
            }
            let klen = u32::from_le_bytes(in_payload[pos..pos + 4].try_into().unwrap()) as usize;
            let vlen =
                u32::from_le_bytes(in_payload[pos + 4..pos + 8].try_into().unwrap()) as usize;
            pos += 8;
            if klen == 0
                || klen > MAX_MACRO_KEY_LEN
                || klen > in_payload.len().saturating_sub(pos)
            {
                return Self::err_response(KmtlStatus::ErrInval, "invalid macro key", out_cap);
            }
            let kbytes = &in_payload[pos..pos + klen];
            if kbytes.iter().any(|&b| b == 0 || b == b'\n' || b == b'\r') {
                return Self::err_response(
                    KmtlStatus::ErrInval,
                    "invalid byte in macro key",
                    out_cap,
                );
            }
            let Ok(key) = std::str::from_utf8(kbytes) else {
                return Self::err_response(KmtlStatus::ErrInval, "macro key not UTF-8", out_cap);
            };
            pos += klen;
            if vlen > MAX_MACRO_VAL_LEN || vlen > in_payload.len().saturating_sub(pos) {
                return Self::err_response(KmtlStatus::ErrInval, "invalid macro value", out_cap);
            }
            let vbytes = &in_payload[pos..pos + vlen];
            if vbytes.iter().any(|&b| b == 0 || b == b'\n' || b == b'\r') {
                return Self::err_response(
                    KmtlStatus::ErrInval,
                    "invalid byte in macro value",
                    out_cap,
                );
            }
            let Ok(val) = std::str::from_utf8(vbytes) else {
                return Self::err_response(KmtlStatus::ErrInval, "macro val not UTF-8", out_cap);
            };
            pos += vlen;
            macro_bytes = macro_bytes.saturating_add(klen).saturating_add(vlen);
            macros.push(KmtlMacro {
                key: key.to_string(),
                val: val.to_string(),
            });
        }

        let charged_bytes = src_len.saturating_add(macro_bytes);
        let client_lib_bytes: usize = self
            .libraries
            .values()
            .filter(|l| l.client_id == req.client_id)
            .map(|l| l.byte_len)
            .sum();
        if self.total_lib_bytes > MAX_TOTAL_LIB_BYTES.saturating_sub(charged_bytes)
            || client_lib_bytes > MAX_LIB_BYTES_PER_CLIENT.saturating_sub(charged_bytes)
        {
            return Self::err_response(KmtlStatus::ErrNomem, "library quota exhausted", out_cap);
        }

        let handle = match self.peek_handle() {
            Ok(h) => h,
            Err((st, msg)) => return Self::err_response(st, msg, out_cap),
        };
        let compile_req = CompileSourceRequest {
            fast_math: opts.fast_math != 0,
            language_version: opts.language_version,
            source: source.to_string(),
            macros,
        };
        let MetalMode::Sync(ref mut backend) = self.mode else {
            return Self::err_response(
                KmtlStatus::ErrUnsupp,
                "runtime MSL source compilation not supported; use .metallib",
                out_cap,
            );
        };
        let names = match backend.create_library_source(handle, &compile_req) {
            Ok(n) => n,
            Err(e) => return Self::err_response(e.status, &e.message, out_cap),
        };
        self.commit_handle();
        self.libraries.insert(
            handle,
            LibraryMeta {
                client_id: req.client_id,
                byte_len: charged_bytes,
            },
        );
        self.total_lib_bytes += charged_bytes;
        let extra = Self::encode_names(&names, out_cap);
        Self::ok_response(handle, 0, 0, extra, out_cap)
    }

    fn handle_create_library_data(
        &mut self,
        req: &KmtlReqHdr,
        in_payload: &[u8],
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        if !self.clients.contains_key(&req.client_id) {
            return Self::err_response(KmtlStatus::ErrPerm, "unknown client", out_cap);
        }
        let client_libs = self
            .libraries
            .values()
            .filter(|l| l.client_id == req.client_id)
            .count();
        if client_libs >= KMTL_MAX_LIBS_PER_CLIENT {
            return Self::err_response(KmtlStatus::ErrNomem, "library limit reached", out_cap);
        }
        if in_payload.is_empty() || in_payload.len() > KMTL_MAX_LIB_BINARY_BYTES {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "metallib payload empty or oversized",
                out_cap,
            );
        }
        let client_lib_bytes: usize = self
            .libraries
            .values()
            .filter(|l| l.client_id == req.client_id)
            .map(|l| l.byte_len)
            .sum();
        if self.total_lib_bytes > MAX_TOTAL_LIB_BYTES.saturating_sub(in_payload.len())
            || client_lib_bytes > MAX_LIB_BYTES_PER_CLIENT.saturating_sub(in_payload.len())
        {
            return Self::err_response(
                KmtlStatus::ErrNomem,
                "binary library quota exhausted",
                out_cap,
            );
        }
        let handle = match self.peek_handle() {
            Ok(h) => h,
            Err((st, msg)) => return Self::err_response(st, msg, out_cap),
        };
        let MetalMode::Sync(ref mut backend) = self.mode else {
            return Self::err_response(KmtlStatus::ErrIo, "async mode requires VQ0", out_cap);
        };
        let names = match backend.create_library_data(handle, in_payload) {
            Ok(n) => n,
            Err(e) => return Self::err_response(e.status, &e.message, out_cap),
        };
        self.commit_handle();
        self.libraries.insert(
            handle,
            LibraryMeta {
                client_id: req.client_id,
                byte_len: in_payload.len(),
            },
        );
        self.total_lib_bytes += in_payload.len();
        let extra = Self::encode_names(&names, out_cap);
        Self::ok_response(handle, 0, 0, extra, out_cap)
    }

    fn handle_destroy_library(
        &mut self,
        req: &KmtlReqHdr,
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        let Some(&meta) = self.libraries.get(&req.handle) else {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown library handle", out_cap);
        };
        if meta.client_id != req.client_id {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown library handle", out_cap);
        }
        self.libraries.remove(&req.handle);
        self.total_lib_bytes = self.total_lib_bytes.saturating_sub(meta.byte_len);
        if let MetalMode::Sync(ref mut backend) = self.mode {
            backend.destroy_library(req.handle);
        }
        Self::ok_response(0, 0, 0, Vec::new(), out_cap)
    }

    fn handle_create_function(
        &mut self,
        req: &KmtlReqHdr,
        in_payload: &[u8],
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        if !self.clients.contains_key(&req.client_id) {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown library handle", out_cap);
        }
        let Some(&lib_meta) = self.libraries.get(&req.handle) else {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown library handle", out_cap);
        };
        if lib_meta.client_id != req.client_id {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown library handle", out_cap);
        }
        let client_fns = self
            .functions
            .values()
            .filter(|f| f.client_id == req.client_id)
            .count();
        if client_fns >= KMTL_MAX_FNS_PER_CLIENT {
            return Self::err_response(KmtlStatus::ErrNomem, "function limit reached", out_cap);
        }
        let Some(fr) = KmtlFunctionReq::decode(in_payload) else {
            return Self::err_response(KmtlStatus::ErrInval, "truncated function request", out_cap);
        };
        let name_len = fr.name_len as usize;
        let mut pos = KmtlFunctionReq::WIRE_LEN;
        if name_len == 0
            || name_len > MAX_FUNC_NAME_LEN
            || name_len > in_payload.len().saturating_sub(pos)
            || fr.num_constants > KMTL_MAX_FUNC_CONSTANTS
        {
            return Self::err_response(KmtlStatus::ErrInval, "malformed function request", out_cap);
        }
        let name_bytes = &in_payload[pos..pos + name_len];
        if name_bytes.contains(&0) {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "embedded NUL in function name",
                out_cap,
            );
        }
        let Ok(name) = std::str::from_utf8(name_bytes) else {
            return Self::err_response(KmtlStatus::ErrInval, "function name not UTF-8", out_cap);
        };
        let Some(aligned_pos) = align_up_usize(pos + name_len, 8) else {
            return Self::err_response(KmtlStatus::ErrInval, "function request overflow", out_cap);
        };
        pos = aligned_pos;
        if pos > in_payload.len() {
            return Self::err_response(KmtlStatus::ErrInval, "truncated function request", out_cap);
        }

        let mut constants = Vec::with_capacity(fr.num_constants as usize);
        let mut seen_idx = BTreeSet::new();
        for _ in 0..fr.num_constants {
            let Some(fc) = KmtlFuncConst::decode(&in_payload[pos..]) else {
                return Self::err_response(
                    KmtlStatus::ErrInval,
                    "truncated function constant",
                    out_cap,
                );
            };
            pos += KmtlFuncConst::WIRE_LEN;
            let Some(exp_len) = KmtlFuncConst::expected_type_size(fc.data_type) else {
                return Self::err_response(
                    KmtlStatus::ErrInval,
                    "unsupported function constant type",
                    out_cap,
                );
            };
            let Some(pad_len) = align_up_usize(fc.value_len as usize, 8) else {
                return Self::err_response(
                    KmtlStatus::ErrInval,
                    "function constant length overflow",
                    out_cap,
                );
            };
            if (fc.value_len as usize) != exp_len
                || pad_len > in_payload.len().saturating_sub(pos)
                || fc.index > 65535
            {
                return Self::err_response(
                    KmtlStatus::ErrInval,
                    "invalid function constant",
                    out_cap,
                );
            }
            if !seen_idx.insert(fc.index) {
                return Self::err_response(
                    KmtlStatus::ErrInval,
                    "duplicate function constant index",
                    out_cap,
                );
            }
            constants.push(FunctionConstant {
                index: fc.index,
                data_type: fc.data_type,
                value: in_payload[pos..pos + exp_len].to_vec(),
            });
            pos += pad_len;
        }

        let handle = match self.peek_handle() {
            Ok(h) => h,
            Err((st, msg)) => return Self::err_response(st, msg, out_cap),
        };
        let MetalMode::Sync(ref mut backend) = self.mode else {
            return Self::err_response(KmtlStatus::ErrIo, "async mode requires VQ0", out_cap);
        };
        let fn_info = match backend.create_function(handle, req.handle, name, &constants) {
            Ok(info) => info,
            Err(e) => return Self::err_response(e.status, &e.message, out_cap),
        };
        let fn_type = if fn_info.function_type == 0 {
            KMTL_FN_TYPE_KERNEL
        } else {
            fn_info.function_type
        };
        self.commit_handle();
        self.functions.insert(
            handle,
            FunctionMeta {
                client_id: req.client_id,
                function_type: fn_type,
            },
        );
        Self::ok_response(handle, fn_type as u64, 0, Vec::new(), out_cap)
    }

    fn handle_destroy_function(
        &mut self,
        req: &KmtlReqHdr,
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        let Some(&meta) = self.functions.get(&req.handle) else {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown function handle", out_cap);
        };
        if meta.client_id != req.client_id {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown function handle", out_cap);
        }
        self.functions.remove(&req.handle);
        if let MetalMode::Sync(ref mut backend) = self.mode {
            backend.destroy_function(req.handle);
        }
        Self::ok_response(0, 0, 0, Vec::new(), out_cap)
    }

    fn handle_create_pipeline(
        &mut self,
        req: &KmtlReqHdr,
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        if !self.clients.contains_key(&req.client_id) {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown function handle", out_cap);
        }
        let Some(&fn_meta) = self.functions.get(&req.handle) else {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown function handle", out_cap);
        };
        if fn_meta.client_id != req.client_id {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown function handle", out_cap);
        }
        let client_psos = self
            .pipelines
            .values()
            .filter(|p| p.client_id == req.client_id)
            .count();
        if client_psos >= KMTL_MAX_PSOS_PER_CLIENT {
            return Self::err_response(KmtlStatus::ErrNomem, "pipeline limit reached", out_cap);
        }
        let dev_max_tg = self.caps.max_threads_per_threadgroup[0];
        if req.arg0 > dev_max_tg as u64 {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "maxTotalThreadsPerThreadgroup exceeds device limit",
                out_cap,
            );
        }
        let req_max_tg = if req.arg0 == 0 {
            dev_max_tg
        } else {
            req.arg0 as u32
        };
        let handle = match self.peek_handle() {
            Ok(h) => h,
            Err((st, msg)) => return Self::err_response(st, msg, out_cap),
        };
        let MetalMode::Sync(ref mut backend) = self.mode else {
            return Self::err_response(KmtlStatus::ErrIo, "async mode requires VQ0", out_cap);
        };
        let info = match backend.create_compute_pipeline(handle, req.handle, req_max_tg) {
            Ok(i) => i,
            Err(e) => return Self::err_response(e.status, &e.message, out_cap),
        };
        self.commit_handle();
        self.pipelines.insert(
            handle,
            PipelineMeta {
                client_id: req.client_id,
                max_total_threads: info.max_total_threads_per_threadgroup,
            },
        );
        let packed = (info.max_total_threads_per_threadgroup as u64)
            | ((info.thread_execution_width as u64) << 32);
        Self::ok_response(handle, packed, 0, Vec::new(), out_cap)
    }

    fn handle_destroy_pipeline(
        &mut self,
        req: &KmtlReqHdr,
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        let Some(&meta) = self.pipelines.get(&req.handle) else {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown pipeline handle", out_cap);
        };
        if meta.client_id != req.client_id {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown pipeline handle", out_cap);
        }
        self.pipelines.remove(&req.handle);
        if let MetalMode::Sync(ref mut backend) = self.mode {
            backend.destroy_pipeline(req.handle);
        }
        Self::ok_response(0, 0, 0, Vec::new(), out_cap)
    }

    fn handle_create_queue(
        &mut self,
        req: &KmtlReqHdr,
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        if !self.clients.contains_key(&req.client_id) {
            return Self::err_response(KmtlStatus::ErrPerm, "unknown client", out_cap);
        }
        let client_qs = self
            .queues
            .values()
            .filter(|q| q.client_id == req.client_id)
            .count();
        if client_qs >= KMTL_MAX_QUEUES_PER_CLIENT {
            return Self::err_response(KmtlStatus::ErrNomem, "queue limit reached", out_cap);
        }
        let handle = match self.peek_handle() {
            Ok(h) => h,
            Err((st, msg)) => return Self::err_response(st, msg, out_cap),
        };
        self.commit_handle();
        self.queues.insert(
            handle,
            QueueMeta {
                client_id: req.client_id,
                submitted_seq: 0,
                completed_seq: 0,
                last_timing: CommitTiming::default(),
            },
        );
        Self::ok_response(handle, 0, 0, Vec::new(), out_cap)
    }

    fn handle_destroy_queue(
        &mut self,
        req: &KmtlReqHdr,
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        let Some(&meta) = self.queues.get(&req.handle) else {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown queue handle", out_cap);
        };
        if meta.client_id != req.client_id {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown queue handle", out_cap);
        }
        if meta.completed_seq < meta.submitted_seq {
            if let (Some(ref shm), MetalMode::Sync(ref mut backend)) = (&self.shm, &mut self.mode) {
                let _ = backend.wait_queue(req.handle, meta.submitted_seq, shm);
            }
        }
        self.queues.remove(&req.handle);
        Self::ok_response(0, 0, 0, Vec::new(), out_cap)
    }

    fn handle_create_texture(
        &mut self,
        req: &KmtlReqHdr,
        in_payload: &[u8],
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        if !self.clients.contains_key(&req.client_id) {
            return Self::err_response(KmtlStatus::ErrPerm, "unknown client", out_cap);
        }
        let client_texs = self
            .textures
            .values()
            .filter(|t| t.client_id == req.client_id)
            .count();
        if client_texs >= KMTL_MAX_TEXTURES_PER_CLIENT {
            return Self::err_response(KmtlStatus::ErrNomem, "texture limit reached", out_cap);
        }
        if in_payload.len() != KmtlTextureDesc::WIRE_LEN {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "invalid texture descriptor size",
                out_cap,
            );
        }
        let Some(td) = KmtlTextureDesc::decode(in_payload) else {
            return Self::err_response(KmtlStatus::ErrInval, "malformed texture descriptor", out_cap);
        };
        if let Err(msg) = validate_texture_desc(&td) {
            return Self::err_response(KmtlStatus::ErrInval, msg, out_cap);
        }
        let storage_mode = if (td.flags & KMTL_TEX_DESC_FLAG_VIEW) != 0 {
            let Some(&parent) = self.textures.get(&td.parent_handle) else {
                return Self::err_response(
                    KmtlStatus::ErrNoent,
                    "unknown parent texture handle",
                    out_cap,
                );
            };
            if parent.client_id != req.client_id {
                return Self::err_response(
                    KmtlStatus::ErrNoent,
                    "unknown parent texture handle",
                    out_cap,
                );
            }
            parent.storage_mode
        } else {
            td.storage_mode
        };
        let handle = match self.peek_handle() {
            Ok(h) => h,
            Err((st, msg)) => return Self::err_response(st, msg, out_cap),
        };
        let MetalMode::Sync(ref mut backend) = self.mode else {
            return Self::err_response(KmtlStatus::ErrIo, "async mode requires VQ0", out_cap);
        };
        let info = match backend.create_texture(handle, &td) {
            Ok(i) => i,
            Err(e) => return Self::err_response(e.status, &e.message, out_cap),
        };
        self.commit_handle();
        self.textures.insert(
            handle,
            TextureMeta {
                client_id: req.client_id,
                storage_mode,
            },
        );
        let arg1 = (info.mipmap_level_count as u64) | ((info.sample_count as u64) << 32);
        Self::ok_response(handle, info.allocated_size, arg1, Vec::new(), out_cap)
    }

    fn handle_destroy_texture(
        &mut self,
        req: &KmtlReqHdr,
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        let Some(&meta) = self.textures.get(&req.handle) else {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown texture handle", out_cap);
        };
        if meta.client_id != req.client_id {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown texture handle", out_cap);
        }
        self.textures.remove(&req.handle);
        if let MetalMode::Sync(ref mut backend) = self.mode {
            backend.destroy_texture(req.handle);
        }
        Self::ok_response(0, 0, 0, Vec::new(), out_cap)
    }

    fn handle_texture_replace_region(
        &mut self,
        req: &KmtlReqHdr,
        in_payload: &[u8],
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        let Some(&meta) = self.textures.get(&req.handle) else {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown texture handle", out_cap);
        };
        if meta.client_id != req.client_id {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown texture handle", out_cap);
        }
        if meta.storage_mode >= 2 {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "replaceRegion is not permitted on private or memoryless textures",
                out_cap,
            );
        }
        if in_payload.len() < KmtlTexRegionReq::WIRE_LEN {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "invalid replaceRegion payload size",
                out_cap,
            );
        }
        let Some(rr) = KmtlTexRegionReq::decode(in_payload) else {
            return Self::err_response(KmtlStatus::ErrInval, "malformed replaceRegion header", out_cap);
        };
        let avail = (in_payload.len() - KmtlTexRegionReq::WIRE_LEN) as u64;
        if rr.width == 0 || rr.height == 0 || rr.depth == 0 || rr.data_len > avail {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "replaceRegion bounds exceed payload",
                out_cap,
            );
        }
        let data = &in_payload[KmtlTexRegionReq::WIRE_LEN..KmtlTexRegionReq::WIRE_LEN + rr.data_len as usize];
        let MetalMode::Sync(ref mut backend) = self.mode else {
            return Self::err_response(KmtlStatus::ErrIo, "async mode requires VQ0", out_cap);
        };
        if let Err(e) = backend.texture_replace_region(req.handle, &rr, data) {
            return Self::err_response(e.status, &e.message, out_cap);
        }
        Self::ok_response(0, 0, 0, Vec::new(), out_cap)
    }

    fn handle_texture_get_bytes(
        &mut self,
        req: &KmtlReqHdr,
        in_payload: &[u8],
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        let Some(&meta) = self.textures.get(&req.handle) else {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown texture handle", out_cap);
        };
        if meta.client_id != req.client_id {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown texture handle", out_cap);
        }
        if meta.storage_mode >= 2 {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "getBytes is not permitted on private or memoryless textures",
                out_cap,
            );
        }
        if in_payload.len() != KmtlTexRegionReq::WIRE_LEN {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "invalid getBytes request size",
                out_cap,
            );
        }
        let Some(rr) = KmtlTexRegionReq::decode(in_payload) else {
            return Self::err_response(KmtlStatus::ErrInval, "malformed getBytes header", out_cap);
        };
        let cap = out_cap.min(KMTL_MAX_OUT_PAYLOAD) as u64;
        if rr.width == 0 || rr.height == 0 || rr.depth == 0 || rr.data_len == 0 || rr.data_len > cap {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "getBytes region or output buffer invalid",
                out_cap,
            );
        }
        let MetalMode::Sync(ref mut backend) = self.mode else {
            return Self::err_response(KmtlStatus::ErrIo, "async mode requires VQ0", out_cap);
        };
        let bytes = match backend.texture_get_bytes(req.handle, &rr) {
            Ok(b) => b,
            Err(e) => return Self::err_response(e.status, &e.message, out_cap),
        };
        Self::ok_response(0, 0, 0, bytes, out_cap)
    }

    fn handle_create_sampler(
        &mut self,
        req: &KmtlReqHdr,
        in_payload: &[u8],
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        if !self.clients.contains_key(&req.client_id) {
            return Self::err_response(KmtlStatus::ErrPerm, "unknown client", out_cap);
        }
        let count = self
            .samplers
            .values()
            .filter(|s| s.client_id == req.client_id)
            .count();
        if count >= KMTL_MAX_SAMPLERS_PER_CLIENT {
            return Self::err_response(KmtlStatus::ErrNomem, "sampler limit reached", out_cap);
        }
        if in_payload.len() != KmtlSamplerDesc::WIRE_LEN {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "invalid sampler descriptor size",
                out_cap,
            );
        }
        let Some(sd) = KmtlSamplerDesc::decode(in_payload) else {
            return Self::err_response(KmtlStatus::ErrInval, "malformed sampler descriptor", out_cap);
        };
        if let Err(msg) = validate_sampler_desc(&sd) {
            return Self::err_response(KmtlStatus::ErrInval, msg, out_cap);
        }
        let handle = match self.peek_handle() {
            Ok(h) => h,
            Err((st, msg)) => return Self::err_response(st, msg, out_cap),
        };
        let MetalMode::Sync(ref mut backend) = self.mode else {
            return Self::err_response(KmtlStatus::ErrIo, "async mode requires VQ0", out_cap);
        };
        if let Err(e) = backend.create_sampler(handle, &sd) {
            return Self::err_response(e.status, &e.message, out_cap);
        }
        self.commit_handle();
        self.samplers.insert(
            handle,
            ClientObjMeta {
                client_id: req.client_id,
            },
        );
        Self::ok_response(handle, 0, 0, Vec::new(), out_cap)
    }

    fn handle_destroy_sampler(
        &mut self,
        req: &KmtlReqHdr,
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        let Some(&meta) = self.samplers.get(&req.handle) else {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown sampler handle", out_cap);
        };
        if meta.client_id != req.client_id {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown sampler handle", out_cap);
        }
        self.samplers.remove(&req.handle);
        if let MetalMode::Sync(ref mut backend) = self.mode {
            backend.destroy_sampler(req.handle);
        }
        Self::ok_response(0, 0, 0, Vec::new(), out_cap)
    }

    fn handle_create_depth_stencil(
        &mut self,
        req: &KmtlReqHdr,
        in_payload: &[u8],
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        if !self.clients.contains_key(&req.client_id) {
            return Self::err_response(KmtlStatus::ErrPerm, "unknown client", out_cap);
        }
        let count = self
            .depth_stencils
            .values()
            .filter(|d| d.client_id == req.client_id)
            .count();
        if count >= KMTL_MAX_DEPTH_STENCILS_PER_CLIENT {
            return Self::err_response(
                KmtlStatus::ErrNomem,
                "depth-stencil state limit reached",
                out_cap,
            );
        }
        if in_payload.len() != KmtlDepthStencilDesc::WIRE_LEN {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "invalid depth-stencil descriptor size",
                out_cap,
            );
        }
        let Some(dsd) = KmtlDepthStencilDesc::decode(in_payload) else {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "malformed depth-stencil descriptor",
                out_cap,
            );
        };
        if let Err(msg) = validate_depth_stencil_desc(&dsd) {
            return Self::err_response(KmtlStatus::ErrInval, msg, out_cap);
        }
        let handle = match self.peek_handle() {
            Ok(h) => h,
            Err((st, msg)) => return Self::err_response(st, msg, out_cap),
        };
        let MetalMode::Sync(ref mut backend) = self.mode else {
            return Self::err_response(KmtlStatus::ErrIo, "async mode requires VQ0", out_cap);
        };
        if let Err(e) = backend.create_depth_stencil(handle, &dsd) {
            return Self::err_response(e.status, &e.message, out_cap);
        }
        self.commit_handle();
        self.depth_stencils.insert(
            handle,
            ClientObjMeta {
                client_id: req.client_id,
            },
        );
        Self::ok_response(handle, 0, 0, Vec::new(), out_cap)
    }

    fn handle_destroy_depth_stencil(
        &mut self,
        req: &KmtlReqHdr,
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        let Some(&meta) = self.depth_stencils.get(&req.handle) else {
            return Self::err_response(
                KmtlStatus::ErrNoent,
                "unknown depth-stencil handle",
                out_cap,
            );
        };
        if meta.client_id != req.client_id {
            return Self::err_response(
                KmtlStatus::ErrNoent,
                "unknown depth-stencil handle",
                out_cap,
            );
        }
        self.depth_stencils.remove(&req.handle);
        if let MetalMode::Sync(ref mut backend) = self.mode {
            backend.destroy_depth_stencil(req.handle);
        }
        Self::ok_response(0, 0, 0, Vec::new(), out_cap)
    }

    fn handle_create_render_pipeline(
        &mut self,
        req: &KmtlReqHdr,
        in_payload: &[u8],
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        if !self.clients.contains_key(&req.client_id) {
            return Self::err_response(KmtlStatus::ErrPerm, "unknown client", out_cap);
        }
        let count = self
            .render_pipelines
            .values()
            .filter(|r| r.client_id == req.client_id)
            .count();
        if count >= KMTL_MAX_RENDER_PSOS_PER_CLIENT {
            return Self::err_response(
                KmtlStatus::ErrNomem,
                "render pipeline limit reached",
                out_cap,
            );
        }
        let rpd = match KmtlRenderPipelineDesc::decode(in_payload) {
            Ok(d) => d,
            Err(msg) => return Self::err_response(KmtlStatus::ErrInval, msg, out_cap),
        };
        let Some(&vfn) = self.functions.get(&rpd.vertex_fn_handle) else {
            return Self::err_response(
                KmtlStatus::ErrNoent,
                "unknown vertex function handle",
                out_cap,
            );
        };
        if vfn.client_id != req.client_id {
            return Self::err_response(
                KmtlStatus::ErrNoent,
                "unknown vertex function handle",
                out_cap,
            );
        }
        if vfn.function_type != KMTL_FN_TYPE_VERTEX {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "vertexFunction is not a vertex shader",
                out_cap,
            );
        }
        if rpd.fragment_fn_handle != 0 {
            let Some(&ffn) = self.functions.get(&rpd.fragment_fn_handle) else {
                return Self::err_response(
                    KmtlStatus::ErrNoent,
                    "unknown fragment function handle",
                    out_cap,
                );
            };
            if ffn.client_id != req.client_id {
                return Self::err_response(
                    KmtlStatus::ErrNoent,
                    "unknown fragment function handle",
                    out_cap,
                );
            }
            if ffn.function_type != KMTL_FN_TYPE_FRAGMENT {
                return Self::err_response(
                    KmtlStatus::ErrInval,
                    "fragmentFunction is not a fragment shader",
                    out_cap,
                );
            }
        }
        let handle = match self.peek_handle() {
            Ok(h) => h,
            Err((st, msg)) => return Self::err_response(st, msg, out_cap),
        };
        let MetalMode::Sync(ref mut backend) = self.mode else {
            return Self::err_response(KmtlStatus::ErrIo, "async mode requires VQ0", out_cap);
        };
        if let Err(e) = backend.create_render_pipeline(handle, &rpd) {
            return Self::err_response(e.status, &e.message, out_cap);
        }
        self.commit_handle();
        self.render_pipelines.insert(
            handle,
            ClientObjMeta {
                client_id: req.client_id,
            },
        );
        Self::ok_response(handle, 0, 0, Vec::new(), out_cap)
    }

    fn handle_destroy_render_pipeline(
        &mut self,
        req: &KmtlReqHdr,
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        let Some(&meta) = self.render_pipelines.get(&req.handle) else {
            return Self::err_response(
                KmtlStatus::ErrNoent,
                "unknown render pipeline handle",
                out_cap,
            );
        };
        if meta.client_id != req.client_id {
            return Self::err_response(
                KmtlStatus::ErrNoent,
                "unknown render pipeline handle",
                out_cap,
            );
        }
        self.render_pipelines.remove(&req.handle);
        if let MetalMode::Sync(ref mut backend) = self.mode {
            backend.destroy_render_pipeline(req.handle);
        }
        Self::ok_response(0, 0, 0, Vec::new(), out_cap)
    }

    fn validate_tg_dims(&self, pso: &PipelineMeta, threads: [u64; 3]) -> bool {
        let [tx, ty, tz] = threads;
        if tx == 0 || ty == 0 || tz == 0 {
            return false;
        }
        if tx > self.caps.max_threads_per_threadgroup[0] as u64
            || ty > self.caps.max_threads_per_threadgroup[1] as u64
            || tz > self.caps.max_threads_per_threadgroup[2] as u64
        {
            return false;
        }
        let Some(total) = tx.checked_mul(ty).and_then(|v| v.checked_mul(tz)) else {
            return false;
        };
        total <= pso.max_total_threads as u64
    }

    fn validate_command_stream(
        &self,
        client_id: u32,
        cmds: &[KmtlCmd],
    ) -> Result<(), &'static str> {
        let mut in_compute = false;
        let mut in_blit = false;
        let mut in_render = false;
        let mut cur_pso: Option<PipelineMeta> = None;
        let mut cur_rpso = false;
        let mut bound_buf: [Option<BufferMeta>; KMTL_MAX_BUFFER_SLOTS as usize] =
            [None; KMTL_MAX_BUFFER_SLOTS as usize];
        let mut vtx_buf: [Option<BufferMeta>; KMTL_MAX_BUFFER_SLOTS as usize] =
            [None; KMTL_MAX_BUFFER_SLOTS as usize];
        let mut frag_buf: [Option<BufferMeta>; KMTL_MAX_BUFFER_SLOTS as usize] =
            [None; KMTL_MAX_BUFFER_SLOTS as usize];
        let mut tg_mem = [0u32; KMTL_MAX_BUFFER_SLOTS as usize];
        let align = self.caps.min_buffer_offset_alignment;
        let max_groups = self.caps.max_workgroups_per_dimension as u64;
        let mut dispatch_count = 0usize;
        let gfx_enabled = (self.caps.flags & KMTL_FEAT_GRAPHICS) != 0;

        for cmd in cmds {
            match cmd {
                KmtlCmd::BeginCompute => {
                    if in_compute || in_blit || in_render {
                        return Err("nested command encoder");
                    }
                    in_compute = true;
                    cur_pso = None;
                    bound_buf = [None; KMTL_MAX_BUFFER_SLOTS as usize];
                    tg_mem = [0u32; KMTL_MAX_BUFFER_SLOTS as usize];
                }
                KmtlCmd::BeginBlit => {
                    if in_compute || in_blit || in_render {
                        return Err("nested command encoder");
                    }
                    in_blit = true;
                }
                KmtlCmd::BeginRenderPass(rp) => {
                    if !gfx_enabled {
                        return Err("graphics commands disabled on compute-only GPU");
                    }
                    if in_compute || in_blit || in_render {
                        return Err("nested command encoder");
                    }
                    for ca in &rp.colors {
                        if ca.tex_handle == 0 {
                            continue;
                        }
                        if ca.load_action > 2 || ca.store_action > 5 {
                            return Err("invalid color attachment load/store action");
                        }
                        self.textures
                            .get(&ca.tex_handle)
                            .filter(|t| t.client_id == client_id)
                            .ok_or("unknown color attachment texture handle")?;
                        if ca.resolve_tex_handle != 0 {
                            self.textures
                                .get(&ca.resolve_tex_handle)
                                .filter(|t| t.client_id == client_id)
                                .ok_or("unknown resolve texture handle")?;
                        }
                    }
                    if rp.depth.tex_handle != 0 {
                        if rp.depth.load_action > 2
                            || rp.depth.store_action > 5
                            || rp.depth.resolve_filter > 2
                        {
                            return Err("invalid depth attachment load/store action");
                        }
                        self.textures
                            .get(&rp.depth.tex_handle)
                            .filter(|t| t.client_id == client_id)
                            .ok_or("unknown depth attachment texture handle")?;
                        if rp.depth.resolve_tex_handle != 0 {
                            self.textures
                                .get(&rp.depth.resolve_tex_handle)
                                .filter(|t| t.client_id == client_id)
                                .ok_or("unknown depth resolve texture handle")?;
                        }
                    }
                    if rp.stencil.tex_handle != 0 {
                        if rp.stencil.load_action > 2
                            || rp.stencil.store_action > 5
                            || rp.stencil.resolve_filter > 1
                        {
                            return Err("invalid stencil attachment load/store action");
                        }
                        self.textures
                            .get(&rp.stencil.tex_handle)
                            .filter(|t| t.client_id == client_id)
                            .ok_or("unknown stencil attachment texture handle")?;
                        if rp.stencil.resolve_tex_handle != 0 {
                            self.textures
                                .get(&rp.stencil.resolve_tex_handle)
                                .filter(|t| t.client_id == client_id)
                                .ok_or("unknown stencil resolve texture handle")?;
                        }
                    }
                    in_render = true;
                    cur_rpso = false;
                    vtx_buf = [None; KMTL_MAX_BUFFER_SLOTS as usize];
                    frag_buf = [None; KMTL_MAX_BUFFER_SLOTS as usize];
                }
                KmtlCmd::EndEncoder => {
                    if !in_compute && !in_blit && !in_render {
                        return Err("EndEncoder without active encoder");
                    }
                    in_compute = false;
                    in_blit = false;
                    in_render = false;
                    cur_pso = None;
                    cur_rpso = false;
                }
                KmtlCmd::SetPipeline { pso_handle } => {
                    if !in_compute {
                        return Err("SetPipeline outside compute encoder");
                    }
                    let pso = self
                        .pipelines
                        .get(pso_handle)
                        .filter(|p| p.client_id == client_id)
                        .copied()
                        .ok_or("unknown pipeline handle")?;
                    cur_pso = Some(pso);
                }
                KmtlCmd::SetBuffer {
                    index,
                    buf_handle,
                    offset,
                } => {
                    if !in_compute {
                        return Err("SetBuffer outside compute encoder");
                    }
                    let slot = bound_buf
                        .get_mut(*index as usize)
                        .ok_or("buffer slot out of range")?;
                    if *buf_handle == 0 {
                        if *offset != 0 {
                            return Err("non-zero offset with null buffer handle");
                        }
                        *slot = None;
                    } else {
                        let buf = self
                            .buffers
                            .get(buf_handle)
                            .filter(|b| b.client_id == client_id)
                            .copied()
                            .ok_or("unknown buffer handle")?;
                        if *offset >= buf.aligned_len || (*offset % align) != 0 {
                            return Err("invalid or unaligned buffer offset");
                        }
                        *slot = Some(buf);
                    }
                }
                KmtlCmd::SetBufferOffset { index, offset } => {
                    if !in_compute {
                        return Err("SetBufferOffset outside compute encoder");
                    }
                    let buf = bound_buf
                        .get(*index as usize)
                        .and_then(|b| *b)
                        .ok_or("buffer slot not bound")?;
                    if *offset >= buf.aligned_len || (*offset % align) != 0 {
                        return Err("invalid or unaligned buffer offset");
                    }
                }
                KmtlCmd::SetBytes { index, .. } => {
                    if !in_compute {
                        return Err("SetBytes outside compute encoder");
                    }
                    let slot = bound_buf
                        .get_mut(*index as usize)
                        .ok_or("buffer slot out of range")?;
                    *slot = None;
                }
                KmtlCmd::SetTgMem { index, length } => {
                    if !in_compute {
                        return Err("SetTgMem outside compute encoder");
                    }
                    if *length > self.caps.max_threadgroup_memory_length {
                        return Err("threadgroup memory exceeds device limit");
                    }
                    let slot = tg_mem
                        .get_mut(*index as usize)
                        .ok_or("threadgroup slot out of range")?;
                    *slot = *length;
                    let total: u64 = tg_mem.iter().map(|&v| v as u64).sum();
                    if total > self.caps.max_threadgroup_memory_length as u64 {
                        return Err("total threadgroup memory exceeds device limit");
                    }
                }
                KmtlCmd::DispatchThreadgroups { grid, threads }
                | KmtlCmd::DispatchThreads { grid, threads } => {
                    if !in_compute {
                        return Err("dispatch outside compute encoder");
                    }
                    dispatch_count += 1;
                    if dispatch_count > KMTL_MAX_DISPATCHES_PER_COMMIT {
                        return Err("too many dispatches in single commit");
                    }
                    let pso = cur_pso.as_ref().ok_or("dispatch without pipeline")?;
                    if grid[0] == 0
                        || grid[1] == 0
                        || grid[2] == 0
                        || !self.validate_tg_dims(pso, *threads)
                    {
                        return Err("invalid dispatch dimensions");
                    }
                    let is_tg = matches!(cmd, KmtlCmd::DispatchThreadgroups { .. });
                    for d in 0..3 {
                        let groups = if is_tg {
                            grid[d]
                        } else {
                            grid[d].div_ceil(threads[d])
                        };
                        if groups == 0 || groups > max_groups {
                            return Err("dispatch workgroup count exceeds device limit");
                        }
                    }
                }
                KmtlCmd::DispatchIndirect {
                    buf_handle,
                    offset,
                    threads,
                } => {
                    if !in_compute {
                        return Err("dispatch indirect outside compute encoder");
                    }
                    dispatch_count += 1;
                    if dispatch_count > KMTL_MAX_DISPATCHES_PER_COMMIT {
                        return Err("too many dispatches in single commit");
                    }
                    let pso = cur_pso.as_ref().ok_or("dispatch without pipeline")?;
                    let buf = self
                        .buffers
                        .get(buf_handle)
                        .filter(|b| b.client_id == client_id)
                        .ok_or("unknown indirect buffer")?;
                    if (*offset & 3) != 0
                        || *offset > buf.aligned_len
                        || buf.aligned_len - *offset < 12
                        || !self.validate_tg_dims(pso, *threads)
                    {
                        return Err("invalid indirect dispatch parameters");
                    }
                }
                KmtlCmd::MemoryBarrier { .. } => {
                    if !in_compute {
                        return Err("MemoryBarrier outside compute encoder");
                    }
                }
                KmtlCmd::BlitCopyBuffer {
                    src_handle,
                    src_offset,
                    dst_handle,
                    dst_offset,
                    size,
                } => {
                    if !in_blit {
                        return Err("BlitCopyBuffer outside blit encoder");
                    }
                    let src = self
                        .buffers
                        .get(src_handle)
                        .filter(|b| b.client_id == client_id)
                        .ok_or("unknown blit source buffer")?;
                    let dst = self
                        .buffers
                        .get(dst_handle)
                        .filter(|b| b.client_id == client_id)
                        .ok_or("unknown blit destination buffer")?;
                    if *src_offset > src.aligned_len
                        || *dst_offset > dst.aligned_len
                        || *size > src.aligned_len - *src_offset
                        || *size > dst.aligned_len - *dst_offset
                    {
                        return Err("blit copy out of bounds");
                    }
                }
                KmtlCmd::BlitFillBuffer {
                    dst_handle,
                    offset,
                    size,
                    ..
                } => {
                    if !in_blit {
                        return Err("BlitFillBuffer outside blit encoder");
                    }
                    let dst = self
                        .buffers
                        .get(dst_handle)
                        .filter(|b| b.client_id == client_id)
                        .ok_or("unknown blit fill buffer")?;
                    if *offset > dst.aligned_len || *size > dst.aligned_len - *offset {
                        return Err("blit fill out of bounds");
                    }
                }
                KmtlCmd::SetComputeTexture { tex_handle, .. } => {
                    if !gfx_enabled {
                        return Err("graphics commands disabled on compute-only GPU");
                    }
                    if !in_compute {
                        return Err("SetComputeTexture outside compute encoder");
                    }
                    if *tex_handle != 0 {
                        self.textures
                            .get(tex_handle)
                            .filter(|t| t.client_id == client_id)
                            .ok_or("unknown texture handle")?;
                    }
                }
                KmtlCmd::SetComputeSampler { sampler_handle, .. } => {
                    if !gfx_enabled {
                        return Err("graphics commands disabled on compute-only GPU");
                    }
                    if !in_compute {
                        return Err("SetComputeSampler outside compute encoder");
                    }
                    if *sampler_handle != 0 {
                        self.samplers
                            .get(sampler_handle)
                            .filter(|s| s.client_id == client_id)
                            .ok_or("unknown sampler handle")?;
                    }
                }
                KmtlCmd::BlitCopyBufferToTexture(c) | KmtlCmd::BlitCopyTextureToBuffer(c) => {
                    if !gfx_enabled {
                        return Err("graphics commands disabled on compute-only GPU");
                    }
                    if !in_blit {
                        return Err("texture blit outside blit encoder");
                    }
                    let buf = self
                        .buffers
                        .get(&c.buf_handle)
                        .filter(|b| b.client_id == client_id)
                        .ok_or("unknown blit buffer handle")?;
                    self.textures
                        .get(&c.tex_handle)
                        .filter(|t| t.client_id == client_id)
                        .ok_or("unknown blit texture handle")?;
                    if c.buf_offset > buf.aligned_len || c.w == 0 || c.h == 0 || c.d == 0 {
                        return Err("invalid texture blit parameters");
                    }
                }
                KmtlCmd::BlitCopyTextureToTexture(c) => {
                    if !gfx_enabled {
                        return Err("graphics commands disabled on compute-only GPU");
                    }
                    if !in_blit {
                        return Err("BlitCopyTextureToTexture outside blit encoder");
                    }
                    self.textures
                        .get(&c.src_handle)
                        .filter(|t| t.client_id == client_id)
                        .ok_or("unknown blit source texture")?;
                    self.textures
                        .get(&c.dst_handle)
                        .filter(|t| t.client_id == client_id)
                        .ok_or("unknown blit destination texture")?;
                    if c.w == 0 || c.h == 0 || c.d == 0 {
                        return Err("zero-sized texture blit");
                    }
                }
                KmtlCmd::BlitGenerateMipmaps { tex_handle } => {
                    if !gfx_enabled {
                        return Err("graphics commands disabled on compute-only GPU");
                    }
                    if !in_blit {
                        return Err("BlitGenerateMipmaps outside blit encoder");
                    }
                    self.textures
                        .get(tex_handle)
                        .filter(|t| t.client_id == client_id)
                        .ok_or("unknown mipmap texture handle")?;
                }
                KmtlCmd::SetRenderPipeline { pso_handle } => {
                    if !in_render {
                        return Err("SetRenderPipeline outside render pass");
                    }
                    self.render_pipelines
                        .get(pso_handle)
                        .filter(|p| p.client_id == client_id)
                        .ok_or("unknown render pipeline handle")?;
                    cur_rpso = true;
                }
                KmtlCmd::SetDepthStencilState { state_handle } => {
                    if !in_render {
                        return Err("SetDepthStencilState outside render pass");
                    }
                    if *state_handle != 0 {
                        self.depth_stencils
                            .get(state_handle)
                            .filter(|d| d.client_id == client_id)
                            .ok_or("unknown depth-stencil handle")?;
                    }
                }
                KmtlCmd::SetViewport(_)
                | KmtlCmd::SetViewports(_)
                | KmtlCmd::SetScissorRect(_)
                | KmtlCmd::SetScissorRects(_)
                | KmtlCmd::SetCullMode { .. }
                | KmtlCmd::SetFrontFacingWinding { .. }
                | KmtlCmd::SetTriangleFillMode { .. }
                | KmtlCmd::SetDepthBias { .. }
                | KmtlCmd::SetDepthClipMode { .. }
                | KmtlCmd::SetStencilRef { .. }
                | KmtlCmd::SetBlendColor { .. } => {
                    if !in_render {
                        return Err("render state command outside render pass");
                    }
                }
                KmtlCmd::SetVertexBuffer {
                    index,
                    buf_handle,
                    offset,
                } => {
                    if !in_render {
                        return Err("SetVertexBuffer outside render pass");
                    }
                    let slot = vtx_buf
                        .get_mut(*index as usize)
                        .ok_or("buffer slot out of range")?;
                    if *buf_handle == 0 {
                        *slot = None;
                    } else {
                        let buf = self
                            .buffers
                            .get(buf_handle)
                            .filter(|b| b.client_id == client_id)
                            .copied()
                            .ok_or("unknown vertex buffer handle")?;
                        if *offset > buf.aligned_len {
                            return Err("vertex buffer offset out of bounds");
                        }
                        *slot = Some(buf);
                    }
                }
                KmtlCmd::SetVertexBufferOffset { index, offset } => {
                    if !in_render {
                        return Err("SetVertexBufferOffset outside render pass");
                    }
                    let buf = vtx_buf
                        .get(*index as usize)
                        .and_then(|b| *b)
                        .ok_or("vertex buffer slot not bound")?;
                    if *offset > buf.aligned_len {
                        return Err("vertex buffer offset out of bounds");
                    }
                }
                KmtlCmd::SetVertexBytes { index, .. } => {
                    if !in_render {
                        return Err("SetVertexBytes outside render pass");
                    }
                    let slot = vtx_buf
                        .get_mut(*index as usize)
                        .ok_or("buffer slot out of range")?;
                    *slot = None;
                }
                KmtlCmd::SetVertexTexture { tex_handle, .. }
                | KmtlCmd::SetFragmentTexture { tex_handle, .. } => {
                    if !in_render {
                        return Err("SetTexture outside render pass");
                    }
                    if *tex_handle != 0 {
                        self.textures
                            .get(tex_handle)
                            .filter(|t| t.client_id == client_id)
                            .ok_or("unknown texture handle")?;
                    }
                }
                KmtlCmd::SetVertexSampler { sampler_handle, .. }
                | KmtlCmd::SetFragmentSampler { sampler_handle, .. } => {
                    if !in_render {
                        return Err("SetSampler outside render pass");
                    }
                    if *sampler_handle != 0 {
                        self.samplers
                            .get(sampler_handle)
                            .filter(|s| s.client_id == client_id)
                            .ok_or("unknown sampler handle")?;
                    }
                }
                KmtlCmd::SetFragmentBuffer {
                    index,
                    buf_handle,
                    offset,
                } => {
                    if !in_render {
                        return Err("SetFragmentBuffer outside render pass");
                    }
                    let slot = frag_buf
                        .get_mut(*index as usize)
                        .ok_or("buffer slot out of range")?;
                    if *buf_handle == 0 {
                        *slot = None;
                    } else {
                        let buf = self
                            .buffers
                            .get(buf_handle)
                            .filter(|b| b.client_id == client_id)
                            .copied()
                            .ok_or("unknown fragment buffer handle")?;
                        if *offset > buf.aligned_len {
                            return Err("fragment buffer offset out of bounds");
                        }
                        *slot = Some(buf);
                    }
                }
                KmtlCmd::SetFragmentBufferOffset { index, offset } => {
                    if !in_render {
                        return Err("SetFragmentBufferOffset outside render pass");
                    }
                    let buf = frag_buf
                        .get(*index as usize)
                        .and_then(|b| *b)
                        .ok_or("fragment buffer slot not bound")?;
                    if *offset > buf.aligned_len {
                        return Err("fragment buffer offset out of bounds");
                    }
                }
                KmtlCmd::SetFragmentBytes { index, .. } => {
                    if !in_render {
                        return Err("SetFragmentBytes outside render pass");
                    }
                    let slot = frag_buf
                        .get_mut(*index as usize)
                        .ok_or("buffer slot out of range")?;
                    *slot = None;
                }
                KmtlCmd::DrawPrimitives { instance_count, .. } => {
                    if !in_render || !cur_rpso {
                        return Err("DrawPrimitives requires active render pass and pipeline");
                    }
                    if *instance_count == 0 {
                        return Err("DrawPrimitives instance_count must be > 0");
                    }
                }
                KmtlCmd::DrawIndexedPrimitives {
                    index_type,
                    index_count,
                    index_buf_handle,
                    index_buf_offset,
                    instance_count,
                    ..
                } => {
                    if !in_render || !cur_rpso {
                        return Err("DrawIndexedPrimitives requires active render pass and pipeline");
                    }
                    if *instance_count == 0 {
                        return Err("DrawIndexedPrimitives instance_count must be > 0");
                    }
                    let idx_buf = self
                        .buffers
                        .get(index_buf_handle)
                        .filter(|b| b.client_id == client_id)
                        .ok_or("unknown index buffer handle")?;
                    let elem_size: u64 = if *index_type == 0 { 2 } else { 4 };
                    if (*index_buf_offset & (elem_size - 1)) != 0
                        || *index_buf_offset > idx_buf.aligned_len
                        || *index_count > (idx_buf.aligned_len - *index_buf_offset) / elem_size
                    {
                        return Err("index buffer offset or count out of bounds");
                    }
                }
                KmtlCmd::DrawPrimitivesIndirect {
                    buf_handle,
                    buf_offset,
                    ..
                } => {
                    if !in_render || !cur_rpso {
                        return Err("DrawPrimitivesIndirect requires active render pass and pipeline");
                    }
                    let ind_buf = self
                        .buffers
                        .get(buf_handle)
                        .filter(|b| b.client_id == client_id)
                        .ok_or("unknown indirect draw buffer")?;
                    if (*buf_offset & 3) != 0
                        || *buf_offset > ind_buf.aligned_len
                        || ind_buf.aligned_len - *buf_offset < 16
                    {
                        return Err("indirect draw buffer offset out of bounds");
                    }
                }
                KmtlCmd::DrawIndexedPrimitivesIndirect {
                    index_type,
                    index_buf_handle,
                    index_buf_offset,
                    indirect_buf_handle,
                    indirect_buf_offset,
                    ..
                } => {
                    if !in_render || !cur_rpso {
                        return Err(
                            "DrawIndexedPrimitivesIndirect requires active render pass and pipeline",
                        );
                    }
                    let idx_buf = self
                        .buffers
                        .get(index_buf_handle)
                        .filter(|b| b.client_id == client_id)
                        .ok_or("unknown index buffer handle")?;
                    let ind_buf = self
                        .buffers
                        .get(indirect_buf_handle)
                        .filter(|b| b.client_id == client_id)
                        .ok_or("unknown indirect draw buffer")?;
                    let elem_size: u64 = if *index_type == 0 { 2 } else { 4 };
                    if (*index_buf_offset & (elem_size - 1)) != 0
                        || *index_buf_offset > idx_buf.aligned_len
                        || (*indirect_buf_offset & 3) != 0
                        || *indirect_buf_offset > ind_buf.aligned_len
                        || ind_buf.aligned_len - *indirect_buf_offset < 20
                    {
                        return Err("indexed indirect draw buffer offset out of bounds");
                    }
                }
            }
        }
        if in_compute || in_blit || in_render {
            return Err("unclosed command encoder");
        }
        Ok(())
    }

    fn handle_commit(
        &mut self,
        req: &KmtlReqHdr,
        in_payload: &[u8],
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        if !self.clients.contains_key(&req.client_id) {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown queue handle", out_cap);
        }
        let Some(&qmeta) = self.queues.get(&req.handle) else {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown queue handle", out_cap);
        };
        if qmeta.client_id != req.client_id {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown queue handle", out_cap);
        }
        if (req.arg0 & !(KMTL_COMMIT_WAIT_COMPLETED | KMTL_COMMIT_WAIT_SCHEDULED)) != 0 {
            return Self::err_response(KmtlStatus::ErrInval, "unsupported commit flags", out_cap);
        }
        if in_payload.len() > KMTL_MAX_CMD_PAYLOAD {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "command stream exceeds limit",
                out_cap,
            );
        }
        let cmds = match KmtlCmd::decode_stream(in_payload) {
            Ok(c) => c,
            Err(msg) => return Self::err_response(KmtlStatus::ErrInval, msg, out_cap),
        };
        if let Err(msg) = self.validate_command_stream(req.client_id, &cmds) {
            return Self::err_response(KmtlStatus::ErrInval, msg, out_cap);
        }
        let wait_completed = (req.arg0 & KMTL_COMMIT_WAIT_COMPLETED) != 0;
        let (Some(ref shm), MetalMode::Sync(ref mut backend)) = (&self.shm, &mut self.mode) else {
            return Self::err_response(KmtlStatus::ErrIo, "async mode requires VQ0", out_cap);
        };
        let timing = match backend.commit(req.handle, &cmds, shm, wait_completed) {
            Ok(t) => t,
            Err(e) => return Self::err_response(e.status, &e.message, out_cap),
        };

        let q = self.queues.get_mut(&req.handle).unwrap();
        q.submitted_seq = q.submitted_seq.saturating_add(1);
        let seq = q.submitted_seq;
        q.last_timing = timing;
        if wait_completed {
            q.completed_seq = seq;
            Self::ok_response(0, timing.gpu_start_ns, timing.gpu_end_ns, Vec::new(), out_cap)
        } else {
            Self::ok_response(0, seq, 0, Vec::new(), out_cap)
        }
    }

    fn handle_wait_queue(
        &mut self,
        req: &KmtlReqHdr,
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        if !self.clients.contains_key(&req.client_id) {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown queue handle", out_cap);
        }
        let Some(&qmeta) = self.queues.get(&req.handle) else {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown queue handle", out_cap);
        };
        if qmeta.client_id != req.client_id {
            return Self::err_response(KmtlStatus::ErrNoent, "unknown queue handle", out_cap);
        }
        let target = if req.arg0 == 0 {
            qmeta.submitted_seq
        } else {
            req.arg0
        };
        if target > qmeta.submitted_seq {
            return Self::err_response(
                KmtlStatus::ErrInval,
                "wait sequence exceeds submitted command buffers",
                out_cap,
            );
        }
        let timing = if target > qmeta.completed_seq {
            let (Some(ref shm), MetalMode::Sync(ref mut backend)) = (&self.shm, &mut self.mode)
            else {
                return Self::err_response(KmtlStatus::ErrIo, "async mode requires VQ0", out_cap);
            };
            match backend.wait_queue(req.handle, target, shm) {
                Ok(t) => {
                    if let Some(q) = self.queues.get_mut(&req.handle) {
                        q.completed_seq = target;
                        q.last_timing = t;
                    }
                    t
                }
                Err(e) => return Self::err_response(e.status, &e.message, out_cap),
            }
        } else {
            qmeta.last_timing
        };
        Self::ok_response(0, timing.gpu_start_ns, timing.gpu_end_ns, Vec::new(), out_cap)
    }

    fn parse_function_req(in_payload: &[u8]) -> Result<(String, Vec<FunctionConstant>), &'static str> {
        let fr = KmtlFunctionReq::decode(in_payload).ok_or("truncated function request")?;
        let name_len = fr.name_len as usize;
        let mut pos = KmtlFunctionReq::WIRE_LEN;
        if name_len == 0
            || name_len > MAX_FUNC_NAME_LEN
            || name_len > in_payload.len().saturating_sub(pos)
            || fr.num_constants > KMTL_MAX_FUNC_CONSTANTS
        {
            return Err("malformed function request");
        }
        let name_bytes = &in_payload[pos..pos + name_len];
        if name_bytes.contains(&0) {
            return Err("embedded NUL in function name");
        }
        let name = std::str::from_utf8(name_bytes).map_err(|_| "function name not UTF-8")?;
        pos = align_up_usize(pos + name_len, 8).ok_or("function request overflow")?;
        if pos > in_payload.len() {
            return Err("truncated function request");
        }

        let mut constants = Vec::with_capacity(fr.num_constants as usize);
        let mut seen_idx = BTreeSet::new();
        for _ in 0..fr.num_constants {
            let fc = KmtlFuncConst::decode(&in_payload[pos..]).ok_or("truncated function constant")?;
            pos += KmtlFuncConst::WIRE_LEN;
            let exp_len = KmtlFuncConst::expected_type_size(fc.data_type)
                .ok_or("unsupported function constant type")?;
            let pad_len =
                align_up_usize(fc.value_len as usize, 8).ok_or("function constant length overflow")?;
            if (fc.value_len as usize) != exp_len
                || pad_len > in_payload.len().saturating_sub(pos)
                || fc.index > 65535
            {
                return Err("invalid function constant");
            }
            if !seen_idx.insert(fc.index) {
                return Err("duplicate function constant index");
            }
            constants.push(FunctionConstant {
                index: fc.index,
                data_type: fc.data_type,
                value: in_payload[pos..pos + exp_len].to_vec(),
            });
            pos += pad_len;
        }
        Ok((name.to_string(), constants))
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_async_job(
        &mut self,
        head_index: u16,
        out_segs: Vec<(u64, u32)>,
        out_cap: usize,
        op: HostMetalOp,
        handle: u64,
        write_body: impl FnOnce(&mut Vec<u8>),
        action: PendingMetalAction,
    ) {
        let MetalMode::AsyncHost(ref mut a) = self.mode else {
            return;
        };
        let req_id = a.alloc_req_id();
        let reset_gen = a.reset_gen;
        let mut frame = encode_host_hdr(req_id, op, handle);
        write_body(&mut frame);
        a.pending_to_host.push_back(frame);
        a.in_flight.insert(
            req_id,
            InFlightMetalJob {
                reset_gen,
                head_index,
                out_segs,
                out_cap,
                action,
            },
        );
    }

    fn has_inflight_for_client(&self, client_id: u32) -> bool {
        match self.mode {
            MetalMode::AsyncHost(ref a) => a
                .in_flight
                .values()
                .any(|j| j.action.client_id() == client_id),
            MetalMode::Sync(_) => false,
        }
    }

    fn inflight_client_quotas(&self, client_id: u32) -> (usize, usize, usize, usize, usize) {
        let MetalMode::AsyncHost(ref a) = self.mode else {
            return (0, 0, 0, 0, 0);
        };
        let (mut bufs, mut libs, mut lib_bytes, mut fns, mut psos) = (0, 0, 0usize, 0, 0);
        for j in a.in_flight.values() {
            match j.action {
                PendingMetalAction::CreateBuffer { client_id: c, .. } if c == client_id => {
                    bufs += 1;
                }
                PendingMetalAction::CreateLibraryData {
                    client_id: c,
                    byte_len,
                    ..
                } if c == client_id => {
                    libs += 1;
                    lib_bytes = lib_bytes.saturating_add(byte_len);
                }
                PendingMetalAction::CreateFunction { client_id: c, .. } if c == client_id => {
                    fns += 1;
                }
                PendingMetalAction::CreateComputePipeline { client_id: c, .. }
                    if c == client_id =>
                {
                    psos += 1;
                }
                _ => {}
            }
        }
        (bufs, libs, lib_bytes, fns, psos)
    }

    fn inflight_graphics_quotas(&self, client_id: u32) -> (usize, usize, usize, usize) {
        let MetalMode::AsyncHost(ref a) = self.mode else {
            return (0, 0, 0, 0);
        };
        let (mut texs, mut samps, mut dss, mut rpsos) = (0, 0, 0, 0);
        for j in a.in_flight.values() {
            match j.action {
                PendingMetalAction::CreateTexture { client_id: c, .. } if c == client_id => {
                    texs += 1;
                }
                PendingMetalAction::CreateSampler { client_id: c, .. } if c == client_id => {
                    samps += 1;
                }
                PendingMetalAction::CreateDepthStencil { client_id: c, .. } if c == client_id => {
                    dss += 1;
                }
                PendingMetalAction::CreateRenderPipeline { client_id: c, .. }
                    if c == client_id =>
                {
                    rpsos += 1;
                }
                _ => {}
            }
        }
        (texs, samps, dss, rpsos)
    }

    #[allow(clippy::type_complexity)]
    fn collect_client_close_for_async(
        &mut self,
        client_id: u32,
    ) -> (
        Vec<u64>,
        Vec<u64>,
        Vec<u64>,
        Vec<u64>,
        Vec<u64>,
        Vec<u64>,
        Vec<u64>,
        Vec<u64>,
        Vec<(u64, u64)>,
    ) {
        self.clients.remove(&client_id);

        let q_handles: Vec<u64> = self
            .queues
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        for h in q_handles {
            self.queues.remove(&h);
        }

        let p_handles: Vec<u64> = self
            .pipelines
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        for h in &p_handles {
            self.pipelines.remove(h);
        }

        let f_handles: Vec<u64> = self
            .functions
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        for h in &f_handles {
            self.functions.remove(h);
        }

        let l_handles: Vec<u64> = self
            .libraries
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        for h in &l_handles {
            if let Some(meta) = self.libraries.remove(h) {
                self.total_lib_bytes = self.total_lib_bytes.saturating_sub(meta.byte_len);
            }
        }

        let rp_handles: Vec<u64> = self
            .render_pipelines
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        for h in &rp_handles {
            self.render_pipelines.remove(h);
        }

        let ds_handles: Vec<u64> = self
            .depth_stencils
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        for h in &ds_handles {
            self.depth_stencils.remove(h);
        }

        let s_handles: Vec<u64> = self
            .samplers
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        for h in &s_handles {
            self.samplers.remove(h);
        }

        let t_handles: Vec<u64> = self
            .textures
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        for h in &t_handles {
            self.textures.remove(h);
        }

        let b_handles: Vec<u64> = self
            .buffers
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        let mut shm_spans = Vec::with_capacity(b_handles.len());
        for h in &b_handles {
            if let Some(meta) = self.buffers.remove(h) {
                shm_spans.push((meta.shm_offset, meta.aligned_len));
            }
        }
        (
            p_handles,
            f_handles,
            l_handles,
            b_handles,
            rp_handles,
            ds_handles,
            s_handles,
            t_handles,
            shm_spans,
        )
    }

    fn dispatch_async_rpc(
        &mut self,
        req: &KmtlReqHdr,
        in_payload: &[u8],
        head_index: u16,
        out_segs: Vec<(u64, u32)>,
        out_cap: usize,
    ) -> AsyncDispatchOutcome {
        if req.magic != KMTL_MAGIC || req.version != KMTL_PROTO_VERSION {
            let (h, e) = Self::err_response(
                KmtlStatus::ErrInval,
                "bad magic or protocol version",
                out_cap,
            );
            return AsyncDispatchOutcome::Immediate(h, e);
        }
        let Some(op) = KmtlOpcode::from_u32(req.opcode) else {
            let (h, e) = Self::err_response(KmtlStatus::ErrUnsupp, "unsupported opcode", out_cap);
            return AsyncDispatchOutcome::Immediate(h, e);
        };

        match op {
            KmtlOpcode::GetDeviceInfo => {
                let info = KmtlDeviceInfo {
                    name: self.caps.name.clone(),
                    registry_id: self.caps.registry_id,
                    max_buffer_length: self.caps.max_buffer_length,
                    recommended_max_working_set_size: self.caps.recommended_max_working_set_size,
                    shm_aperture_bytes: self.shm_size,
                    gpu_family_mask: self.caps.gpu_family_mask,
                    max_threads_per_threadgroup: self.caps.max_threads_per_threadgroup,
                    max_threadgroup_memory_length: self.caps.max_threadgroup_memory_length,
                    host_page_size: self.caps.host_page_size,
                    flags: self.caps.flags,
                };
                let (h, e) = Self::ok_response(0, 0, 0, info.encode().to_vec(), out_cap);
                AsyncDispatchOutcome::Immediate(h, e)
            }

            KmtlOpcode::ClientOpen => {
                if req.client_id == 0 {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrInval,
                        "client_id must be non-zero",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                if self.closing_clients.contains(&req.client_id) {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrIo,
                        "client teardown already in progress",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                if self.clients.contains_key(&req.client_id) {
                    let (ps, fs, ls, bs, rps, dss, samps, texs, spans) =
                        self.collect_client_close_for_async(req.client_id);
                    let has_inflight = self.has_inflight_for_client(req.client_id);
                    if ps.is_empty()
                        && fs.is_empty()
                        && ls.is_empty()
                        && bs.is_empty()
                        && rps.is_empty()
                        && dss.is_empty()
                        && samps.is_empty()
                        && texs.is_empty()
                        && !has_inflight
                    {
                        let gen = self.alloc_client_gen();
                        self.clients.insert(req.client_id, gen);
                        let (h, e) = Self::ok_response(0, 0, 0, Vec::new(), out_cap);
                        return AsyncDispatchOutcome::Immediate(h, e);
                    }
                    // Reserve the client slot until async teardown finishes so another client cannot steal it.
                    self.closing_clients.insert(req.client_id);
                    self.enqueue_async_job(
                        head_index,
                        out_segs,
                        out_cap,
                        HostMetalOp::ClientClose,
                        req.client_id as u64,
                        |buf| {
                            for list in [&ps, &fs, &ls, &bs, &rps, &dss, &samps, &texs] {
                                buf.extend_from_slice(&(list.len() as u32).to_le_bytes());
                                for &h in list {
                                    buf.extend_from_slice(&h.to_le_bytes());
                                }
                            }
                        },
                        PendingMetalAction::ClientClose {
                            client_id: req.client_id,
                            shm_spans: spans,
                            reopen_client_id: Some(req.client_id),
                        },
                    );
                    return AsyncDispatchOutcome::Deferred;
                }
                if self.clients.len().saturating_add(self.closing_clients.len())
                    >= KMTL_MAX_CLIENTS
                {
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrNomem, "client limit reached", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                let gen = self.alloc_client_gen();
                self.clients.insert(req.client_id, gen);
                let (h, e) = Self::ok_response(0, 0, 0, Vec::new(), out_cap);
                AsyncDispatchOutcome::Immediate(h, e)
            }

            KmtlOpcode::ClientClose => {
                let (ps, fs, ls, bs, rps, dss, samps, texs, spans) =
                    self.collect_client_close_for_async(req.client_id);
                let has_inflight = self.has_inflight_for_client(req.client_id);
                if ps.is_empty()
                    && fs.is_empty()
                    && ls.is_empty()
                    && bs.is_empty()
                    && rps.is_empty()
                    && dss.is_empty()
                    && samps.is_empty()
                    && texs.is_empty()
                    && !has_inflight
                {
                    let (h, e) = Self::ok_response(0, 0, 0, Vec::new(), out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                self.closing_clients.insert(req.client_id);
                self.enqueue_async_job(
                    head_index,
                    out_segs,
                    out_cap,
                    HostMetalOp::ClientClose,
                    req.client_id as u64,
                    |buf| {
                        for list in [&ps, &fs, &ls, &bs, &rps, &dss, &samps, &texs] {
                            buf.extend_from_slice(&(list.len() as u32).to_le_bytes());
                            for &h in list {
                                buf.extend_from_slice(&h.to_le_bytes());
                            }
                        }
                    },
                    PendingMetalAction::ClientClose {
                        client_id: req.client_id,
                        shm_spans: spans,
                        reopen_client_id: None,
                    },
                );
                AsyncDispatchOutcome::Deferred
            }

            KmtlOpcode::CreateBuffer => {
                let Some(&session_gen) = self.clients.get(&req.client_id) else {
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrPerm, "unknown client", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                let (inflight_bufs, _, _, _, _) = self.inflight_client_quotas(req.client_id);
                let client_bufs = self
                    .buffers
                    .values()
                    .filter(|b| b.client_id == req.client_id)
                    .count()
                    .saturating_add(inflight_bufs);
                if client_bufs >= KMTL_MAX_BUFFERS_PER_CLIENT {
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrNomem, "buffer limit reached", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                let req_len = if req.arg0 == 0 { 1 } else { req.arg0 };
                let Some(aligned_len) = align_up_u64(req_len, self.caps.host_page_size as u64)
                else {
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrNomem, "buffer size overflow", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                if aligned_len == 0
                    || aligned_len > self.shm_size
                    || aligned_len > self.caps.max_buffer_length
                {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNomem,
                        "buffer exceeds GPU memory limit",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                let Some(ref shm) = self.shm else {
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrUnsupp, "GPU SHM unavailable", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                let Some(shm_off) = self.shm_alloc.alloc(aligned_len) else {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNospc,
                        "GPU SHM aperture full or fragmented",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                let Ok(zero_len) = usize::try_from(aligned_len) else {
                    self.shm_alloc.free(shm_off, aligned_len);
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrNomem, "buffer size overflow", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                if shm.fill_bytes(shm_off, zero_len, 0).is_err() {
                    self.shm_alloc.free(shm_off, aligned_len);
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrIo, "SHM zeroing failed", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                let handle = match self.peek_handle() {
                    Ok(h) => h,
                    Err((st, msg)) => {
                        self.shm_alloc.free(shm_off, aligned_len);
                        let (h, e) = Self::err_response(st, msg, out_cap);
                        return AsyncDispatchOutcome::Immediate(h, e);
                    }
                };
                self.commit_handle();
                self.enqueue_async_job(
                    head_index,
                    out_segs,
                    out_cap,
                    HostMetalOp::CreateBuffer,
                    handle,
                    |buf| {
                        buf.extend_from_slice(&shm_off.to_le_bytes());
                        buf.extend_from_slice(&aligned_len.to_le_bytes());
                        buf.extend_from_slice(&req_len.to_le_bytes());
                    },
                    PendingMetalAction::CreateBuffer {
                        client_id: req.client_id,
                        session_gen,
                        handle,
                        shm_offset: shm_off,
                        aligned_len,
                    },
                );
                AsyncDispatchOutcome::Deferred
            }

            KmtlOpcode::DestroyBuffer => {
                let Some(&meta) = self.buffers.get(&req.handle) else {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNoent,
                        "unknown buffer handle",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                if meta.client_id != req.client_id {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNoent,
                        "unknown buffer handle",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                self.buffers.remove(&req.handle);
                self.enqueue_async_job(
                    head_index,
                    out_segs,
                    out_cap,
                    HostMetalOp::DestroyBuffer,
                    req.handle,
                    |_| {},
                    PendingMetalAction::DestroyBuffer {
                        client_id: req.client_id,
                        shm_offset: meta.shm_offset,
                        aligned_len: meta.aligned_len,
                    },
                );
                AsyncDispatchOutcome::Deferred
            }

            KmtlOpcode::CreateLibrarySource => {
                let Some(&session_gen) = self.clients.get(&req.client_id) else {
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrPerm, "unknown client", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                let (_, inflight_libs, inflight_lib_bytes, _, _) =
                    self.inflight_client_quotas(req.client_id);
                let client_libs = self
                    .libraries
                    .values()
                    .filter(|l| l.client_id == req.client_id)
                    .count()
                    .saturating_add(inflight_libs);
                if client_libs >= KMTL_MAX_LIBS_PER_CLIENT {
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrNomem, "library limit reached", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                let Some(opts) = KmtlCompileOpts::decode(in_payload) else {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrInval,
                        "truncated compile options",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                let src_off = KmtlCompileOpts::WIRE_LEN;
                let src_len = opts.source_len as usize;
                if src_len == 0
                    || src_len > in_payload.len().saturating_sub(src_off)
                    || src_len > KMTL_MAX_LIB_SOURCE_BYTES
                {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrInval,
                        "malformed or oversized source library",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                let src_bytes = &in_payload[src_off..src_off + src_len];
                if src_bytes.contains(&0) || std::str::from_utf8(src_bytes).is_err() {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrInval,
                        "shader source must be valid UTF-8 without NUL",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                let client_lib_bytes: usize = self
                    .libraries
                    .values()
                    .filter(|l| l.client_id == req.client_id)
                    .map(|l| l.byte_len)
                    .sum::<usize>()
                    .saturating_add(inflight_lib_bytes);
                let used_global = self.total_lib_bytes.saturating_add(self.pending_lib_bytes);
                if used_global > MAX_TOTAL_LIB_BYTES.saturating_sub(src_len)
                    || client_lib_bytes > MAX_LIB_BYTES_PER_CLIENT.saturating_sub(src_len)
                {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNomem,
                        "source library quota exhausted",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                let handle = match self.peek_handle() {
                    Ok(h) => h,
                    Err((st, msg)) => {
                        let (h, e) = Self::err_response(st, msg, out_cap);
                        return AsyncDispatchOutcome::Immediate(h, e);
                    }
                };
                self.commit_handle();
                self.pending_lib_bytes = self.pending_lib_bytes.saturating_add(src_len);
                self.enqueue_async_job(
                    head_index,
                    out_segs,
                    out_cap,
                    HostMetalOp::CreateLibrarySource,
                    handle,
                    |buf| {
                        buf.extend_from_slice(&(src_len as u32).to_le_bytes());
                        buf.extend_from_slice(src_bytes);
                    },
                    PendingMetalAction::CreateLibraryData {
                        client_id: req.client_id,
                        session_gen,
                        handle,
                        byte_len: src_len,
                    },
                );
                AsyncDispatchOutcome::Deferred
            }

            KmtlOpcode::CreateLibraryData => {
                let Some(&session_gen) = self.clients.get(&req.client_id) else {
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrPerm, "unknown client", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                let (_, inflight_libs, inflight_lib_bytes, _, _) =
                    self.inflight_client_quotas(req.client_id);
                let client_libs = self
                    .libraries
                    .values()
                    .filter(|l| l.client_id == req.client_id)
                    .count()
                    .saturating_add(inflight_libs);
                if client_libs >= KMTL_MAX_LIBS_PER_CLIENT {
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrNomem, "library limit reached", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                if in_payload.is_empty() || in_payload.len() > KMTL_MAX_LIB_BINARY_BYTES {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrInval,
                        "metallib payload empty or oversized",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                let client_lib_bytes: usize = self
                    .libraries
                    .values()
                    .filter(|l| l.client_id == req.client_id)
                    .map(|l| l.byte_len)
                    .sum::<usize>()
                    .saturating_add(inflight_lib_bytes);
                let used_global = self.total_lib_bytes.saturating_add(self.pending_lib_bytes);
                if used_global > MAX_TOTAL_LIB_BYTES.saturating_sub(in_payload.len())
                    || client_lib_bytes > MAX_LIB_BYTES_PER_CLIENT.saturating_sub(in_payload.len())
                {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNomem,
                        "binary library quota exhausted",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                let handle = match self.peek_handle() {
                    Ok(h) => h,
                    Err((st, msg)) => {
                        let (h, e) = Self::err_response(st, msg, out_cap);
                        return AsyncDispatchOutcome::Immediate(h, e);
                    }
                };
                self.commit_handle();
                self.pending_lib_bytes = self.pending_lib_bytes.saturating_add(in_payload.len());
                self.enqueue_async_job(
                    head_index,
                    out_segs,
                    out_cap,
                    HostMetalOp::CreateLibraryData,
                    handle,
                    |buf| {
                        buf.extend_from_slice(&(in_payload.len() as u32).to_le_bytes());
                        buf.extend_from_slice(in_payload);
                    },
                    PendingMetalAction::CreateLibraryData {
                        client_id: req.client_id,
                        session_gen,
                        handle,
                        byte_len: in_payload.len(),
                    },
                );
                AsyncDispatchOutcome::Deferred
            }

            KmtlOpcode::DestroyLibrary => {
                let Some(&meta) = self.libraries.get(&req.handle) else {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNoent,
                        "unknown library handle",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                if meta.client_id != req.client_id {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNoent,
                        "unknown library handle",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                self.libraries.remove(&req.handle);
                self.total_lib_bytes = self.total_lib_bytes.saturating_sub(meta.byte_len);
                self.enqueue_async_job(
                    head_index,
                    out_segs,
                    out_cap,
                    HostMetalOp::DestroyLibrary,
                    req.handle,
                    |_| {},
                    PendingMetalAction::DestroyLibrary {
                        client_id: req.client_id,
                    },
                );
                AsyncDispatchOutcome::Deferred
            }

            KmtlOpcode::CreateFunction => {
                let Some(&session_gen) = self.clients.get(&req.client_id) else {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNoent,
                        "unknown library handle",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                let Some(&lib_meta) = self.libraries.get(&req.handle) else {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNoent,
                        "unknown library handle",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                if lib_meta.client_id != req.client_id {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNoent,
                        "unknown library handle",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                let (_, _, _, inflight_fns, _) = self.inflight_client_quotas(req.client_id);
                let client_fns = self
                    .functions
                    .values()
                    .filter(|f| f.client_id == req.client_id)
                    .count()
                    .saturating_add(inflight_fns);
                if client_fns >= KMTL_MAX_FNS_PER_CLIENT {
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrNomem, "function limit reached", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                let (name, constants) = match Self::parse_function_req(in_payload) {
                    Ok(v) => v,
                    Err(msg) => {
                        let (h, e) = Self::err_response(KmtlStatus::ErrInval, msg, out_cap);
                        return AsyncDispatchOutcome::Immediate(h, e);
                    }
                };
                let handle = match self.peek_handle() {
                    Ok(h) => h,
                    Err((st, msg)) => {
                        let (h, e) = Self::err_response(st, msg, out_cap);
                        return AsyncDispatchOutcome::Immediate(h, e);
                    }
                };
                self.commit_handle();
                let lib_handle = req.handle;
                self.enqueue_async_job(
                    head_index,
                    out_segs,
                    out_cap,
                    HostMetalOp::CreateFunction,
                    handle,
                    |buf| {
                        buf.extend_from_slice(&lib_handle.to_le_bytes());
                        buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
                        buf.extend_from_slice(&(constants.len() as u32).to_le_bytes());
                        buf.extend_from_slice(name.as_bytes());
                        for c in &constants {
                            buf.extend_from_slice(&c.index.to_le_bytes());
                            buf.extend_from_slice(&c.data_type.to_le_bytes());
                            buf.extend_from_slice(&(c.value.len() as u32).to_le_bytes());
                            buf.extend_from_slice(&c.value);
                        }
                    },
                    PendingMetalAction::CreateFunction {
                        client_id: req.client_id,
                        session_gen,
                        handle,
                    },
                );
                AsyncDispatchOutcome::Deferred
            }

            KmtlOpcode::DestroyFunction => {
                let Some(&meta) = self.functions.get(&req.handle) else {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNoent,
                        "unknown function handle",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                if meta.client_id != req.client_id {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNoent,
                        "unknown function handle",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                self.functions.remove(&req.handle);
                self.enqueue_async_job(
                    head_index,
                    out_segs,
                    out_cap,
                    HostMetalOp::DestroyFunction,
                    req.handle,
                    |_| {},
                    PendingMetalAction::DestroyFunction {
                        client_id: req.client_id,
                    },
                );
                AsyncDispatchOutcome::Deferred
            }

            KmtlOpcode::CreateComputePipeline => {
                let Some(&session_gen) = self.clients.get(&req.client_id) else {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNoent,
                        "unknown function handle",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                let Some(&fn_meta) = self.functions.get(&req.handle) else {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNoent,
                        "unknown function handle",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                if fn_meta.client_id != req.client_id {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNoent,
                        "unknown function handle",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                let (_, _, _, _, inflight_psos) = self.inflight_client_quotas(req.client_id);
                let client_psos = self
                    .pipelines
                    .values()
                    .filter(|p| p.client_id == req.client_id)
                    .count()
                    .saturating_add(inflight_psos);
                if client_psos >= KMTL_MAX_PSOS_PER_CLIENT {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNomem,
                        "pipeline limit reached",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                let dev_max_tg = self.caps.max_threads_per_threadgroup[0];
                if req.arg0 > dev_max_tg as u64 {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrInval,
                        "maxTotalThreadsPerThreadgroup exceeds device limit",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                let req_max_tg = if req.arg0 == 0 {
                    dev_max_tg
                } else {
                    req.arg0 as u32
                };
                let handle = match self.peek_handle() {
                    Ok(h) => h,
                    Err((st, msg)) => {
                        let (h, e) = Self::err_response(st, msg, out_cap);
                        return AsyncDispatchOutcome::Immediate(h, e);
                    }
                };
                self.commit_handle();
                let fn_handle = req.handle;
                self.enqueue_async_job(
                    head_index,
                    out_segs,
                    out_cap,
                    HostMetalOp::CreateComputePipeline,
                    handle,
                    |buf| {
                        buf.extend_from_slice(&fn_handle.to_le_bytes());
                        buf.extend_from_slice(&req_max_tg.to_le_bytes());
                    },
                    PendingMetalAction::CreateComputePipeline {
                        client_id: req.client_id,
                        session_gen,
                        handle,
                    },
                );
                AsyncDispatchOutcome::Deferred
            }

            KmtlOpcode::DestroyPipeline => {
                let Some(&meta) = self.pipelines.get(&req.handle) else {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNoent,
                        "unknown pipeline handle",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                if meta.client_id != req.client_id {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrNoent,
                        "unknown pipeline handle",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                self.pipelines.remove(&req.handle);
                self.enqueue_async_job(
                    head_index,
                    out_segs,
                    out_cap,
                    HostMetalOp::DestroyPipeline,
                    req.handle,
                    |_| {},
                    PendingMetalAction::DestroyPipeline {
                        client_id: req.client_id,
                    },
                );
                AsyncDispatchOutcome::Deferred
            }

            KmtlOpcode::CreateQueue => {
                let (h, e) = self.handle_create_queue(req, out_cap);
                AsyncDispatchOutcome::Immediate(h, e)
            }

            KmtlOpcode::DestroyQueue => {
                let Some(&meta) = self.queues.get(&req.handle) else {
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrNoent, "unknown queue handle", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                if meta.client_id != req.client_id {
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrNoent, "unknown queue handle", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                self.queues.remove(&req.handle);
                if meta.completed_seq >= meta.submitted_seq {
                    let (h, e) = Self::ok_response(0, 0, 0, Vec::new(), out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                self.enqueue_async_job(
                    head_index,
                    out_segs,
                    out_cap,
                    HostMetalOp::WaitQueue,
                    req.handle,
                    |buf| {
                        buf.extend_from_slice(&meta.submitted_seq.to_le_bytes());
                    },
                    PendingMetalAction::DestroyQueue {
                        client_id: req.client_id,
                    },
                );
                AsyncDispatchOutcome::Deferred
            }

            KmtlOpcode::CommitCommandBuffer => {
                let Some(&session_gen) = self.clients.get(&req.client_id) else {
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrNoent, "unknown queue handle", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                let Some(&qmeta) = self.queues.get(&req.handle) else {
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrNoent, "unknown queue handle", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                if qmeta.client_id != req.client_id {
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrNoent, "unknown queue handle", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                if (req.arg0 & !(KMTL_COMMIT_WAIT_COMPLETED | KMTL_COMMIT_WAIT_SCHEDULED)) != 0 {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrInval,
                        "unsupported commit flags",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                if in_payload.len() > KMTL_MAX_CMD_PAYLOAD {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrInval,
                        "command stream exceeds limit",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                let cmds = match KmtlCmd::decode_stream(in_payload) {
                    Ok(c) => c,
                    Err(msg) => {
                        let (h, e) = Self::err_response(KmtlStatus::ErrInval, msg, out_cap);
                        return AsyncDispatchOutcome::Immediate(h, e);
                    }
                };
                if let Err(msg) = self.validate_command_stream(req.client_id, &cmds) {
                    let (h, e) = Self::err_response(KmtlStatus::ErrInval, msg, out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                // Advance submitted_seq immediately at dispatch so pipelined WaitQueue / DestroyQueue
                // always observe the in-flight commit and defer behind it.
                let seq = {
                    let q = self.queues.get_mut(&req.handle).unwrap();
                    q.submitted_seq = q.submitted_seq.saturating_add(1);
                    q.submitted_seq
                };
                let wait_completed = (req.arg0 & KMTL_COMMIT_WAIT_COMPLETED) != 0;
                let flags = req.arg0;
                self.enqueue_async_job(
                    head_index,
                    out_segs,
                    out_cap,
                    HostMetalOp::Commit,
                    req.handle,
                    |buf| {
                        buf.extend_from_slice(&flags.to_le_bytes());
                        buf.extend_from_slice(&(in_payload.len() as u32).to_le_bytes());
                        buf.extend_from_slice(in_payload);
                    },
                    PendingMetalAction::Commit {
                        client_id: req.client_id,
                        session_gen,
                        queue_handle: req.handle,
                        seq,
                        wait_completed,
                    },
                );
                AsyncDispatchOutcome::Deferred
            }

            KmtlOpcode::WaitQueue => {
                let Some(&session_gen) = self.clients.get(&req.client_id) else {
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrNoent, "unknown queue handle", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                let Some(&qmeta) = self.queues.get(&req.handle) else {
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrNoent, "unknown queue handle", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                };
                if qmeta.client_id != req.client_id {
                    let (h, e) =
                        Self::err_response(KmtlStatus::ErrNoent, "unknown queue handle", out_cap);
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                let target = if req.arg0 == 0 {
                    qmeta.submitted_seq
                } else {
                    req.arg0
                };
                if target > qmeta.submitted_seq {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrInval,
                        "wait sequence exceeds submitted command buffers",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                if target <= qmeta.completed_seq {
                    let (h, e) = Self::ok_response(
                        0,
                        qmeta.last_timing.gpu_start_ns,
                        qmeta.last_timing.gpu_end_ns,
                        Vec::new(),
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                self.enqueue_async_job(
                    head_index,
                    out_segs,
                    out_cap,
                    HostMetalOp::WaitQueue,
                    req.handle,
                    |buf| {
                        buf.extend_from_slice(&target.to_le_bytes());
                    },
                    PendingMetalAction::WaitQueue {
                        client_id: req.client_id,
                        session_gen,
                        queue_handle: req.handle,
                        target_seq: target,
                    },
                );
                AsyncDispatchOutcome::Deferred
            }

            KmtlOpcode::CreateTexture
            | KmtlOpcode::DestroyTexture
            | KmtlOpcode::TextureReplaceRegion
            | KmtlOpcode::TextureGetBytes
            | KmtlOpcode::CreateSampler
            | KmtlOpcode::DestroySampler
            | KmtlOpcode::CreateDepthStencil
            | KmtlOpcode::DestroyDepthStencil
            | KmtlOpcode::CreateRenderPipeline
            | KmtlOpcode::DestroyRenderPipeline => {
                if (self.caps.flags & KMTL_FEAT_GRAPHICS) == 0 {
                    let (h, e) = Self::err_response(
                        KmtlStatus::ErrUnsupp,
                        "graphics opcodes disabled on compute-only GPU",
                        out_cap,
                    );
                    return AsyncDispatchOutcome::Immediate(h, e);
                }
                match op {
                    KmtlOpcode::CreateTexture => {
                        let Some(&session_gen) = self.clients.get(&req.client_id) else {
                            let (h, e) =
                                Self::err_response(KmtlStatus::ErrPerm, "unknown client", out_cap);
                            return AsyncDispatchOutcome::Immediate(h, e);
                        };
                        let (inf_tex, _, _, _) = self.inflight_graphics_quotas(req.client_id);
                        let count = self
                            .textures
                            .values()
                            .filter(|t| t.client_id == req.client_id)
                            .count()
                            .saturating_add(inf_tex);
                        if count >= KMTL_MAX_TEXTURES_PER_CLIENT {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrNomem,
                                "texture limit reached",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        if in_payload.len() != KmtlTextureDesc::WIRE_LEN {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrInval,
                                "invalid texture descriptor size",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        let Some(td) = KmtlTextureDesc::decode(in_payload) else {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrInval,
                                "malformed texture descriptor",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        };
                        if let Err(msg) = validate_texture_desc(&td) {
                            let (h, e) = Self::err_response(KmtlStatus::ErrInval, msg, out_cap);
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        let storage_mode = if (td.flags & KMTL_TEX_DESC_FLAG_VIEW) != 0 {
                            let Some(&parent) = self.textures.get(&td.parent_handle) else {
                                let (h, e) = Self::err_response(
                                    KmtlStatus::ErrNoent,
                                    "unknown parent texture handle",
                                    out_cap,
                                );
                                return AsyncDispatchOutcome::Immediate(h, e);
                            };
                            if parent.client_id != req.client_id {
                                let (h, e) = Self::err_response(
                                    KmtlStatus::ErrNoent,
                                    "unknown parent texture handle",
                                    out_cap,
                                );
                                return AsyncDispatchOutcome::Immediate(h, e);
                            }
                            parent.storage_mode
                        } else {
                            td.storage_mode
                        };
                        let handle = match self.peek_handle() {
                            Ok(h) => h,
                            Err((st, msg)) => {
                                let (h, e) = Self::err_response(st, msg, out_cap);
                                return AsyncDispatchOutcome::Immediate(h, e);
                            }
                        };
                        self.commit_handle();
                        self.enqueue_async_job(
                            head_index,
                            out_segs,
                            out_cap,
                            HostMetalOp::CreateTexture,
                            handle,
                            |buf| {
                                buf.extend_from_slice(in_payload);
                            },
                            PendingMetalAction::CreateTexture {
                                client_id: req.client_id,
                                session_gen,
                                handle,
                                storage_mode,
                            },
                        );
                        AsyncDispatchOutcome::Deferred
                    }
                    KmtlOpcode::DestroyTexture => {
                        let Some(&meta) = self.textures.get(&req.handle) else {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrNoent,
                                "unknown texture handle",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        };
                        if meta.client_id != req.client_id {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrNoent,
                                "unknown texture handle",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        self.textures.remove(&req.handle);
                        self.enqueue_async_job(
                            head_index,
                            out_segs,
                            out_cap,
                            HostMetalOp::DestroyTexture,
                            req.handle,
                            |_| {},
                            PendingMetalAction::DestroyTexture {
                                client_id: req.client_id,
                            },
                        );
                        AsyncDispatchOutcome::Deferred
                    }
                    KmtlOpcode::TextureReplaceRegion => {
                        let Some(&meta) = self.textures.get(&req.handle) else {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrNoent,
                                "unknown texture handle",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        };
                        if meta.client_id != req.client_id {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrNoent,
                                "unknown texture handle",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        if meta.storage_mode >= 2 {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrInval,
                                "replaceRegion is not permitted on private or memoryless textures",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        if in_payload.len() < KmtlTexRegionReq::WIRE_LEN {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrInval,
                                "invalid replaceRegion payload size",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        let Some(rr) = KmtlTexRegionReq::decode(in_payload) else {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrInval,
                                "malformed replaceRegion header",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        };
                        let avail = (in_payload.len() - KmtlTexRegionReq::WIRE_LEN) as u64;
                        if rr.width == 0 || rr.height == 0 || rr.depth == 0 || rr.data_len > avail {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrInval,
                                "replaceRegion bounds exceed payload",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        self.enqueue_async_job(
                            head_index,
                            out_segs,
                            out_cap,
                            HostMetalOp::TextureReplaceRegion,
                            req.handle,
                            |buf| {
                                buf.extend_from_slice(&(in_payload.len() as u32).to_le_bytes());
                                buf.extend_from_slice(in_payload);
                            },
                            PendingMetalAction::TextureReplaceRegion {
                                client_id: req.client_id,
                            },
                        );
                        AsyncDispatchOutcome::Deferred
                    }
                    KmtlOpcode::TextureGetBytes => {
                        let Some(&meta) = self.textures.get(&req.handle) else {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrNoent,
                                "unknown texture handle",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        };
                        if meta.client_id != req.client_id {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrNoent,
                                "unknown texture handle",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        if meta.storage_mode >= 2 {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrInval,
                                "getBytes is not permitted on private or memoryless textures",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        if in_payload.len() != KmtlTexRegionReq::WIRE_LEN {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrInval,
                                "invalid getBytes request size",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        let Some(rr) = KmtlTexRegionReq::decode(in_payload) else {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrInval,
                                "malformed getBytes header",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        };
                        let cap = out_cap.min(KMTL_MAX_OUT_PAYLOAD) as u64;
                        if rr.width == 0
                            || rr.height == 0
                            || rr.depth == 0
                            || rr.data_len == 0
                            || rr.data_len > cap
                        {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrInval,
                                "getBytes region or output buffer invalid",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        self.enqueue_async_job(
                            head_index,
                            out_segs,
                            out_cap,
                            HostMetalOp::TextureGetBytes,
                            req.handle,
                            |buf| {
                                buf.extend_from_slice(in_payload);
                            },
                            PendingMetalAction::TextureGetBytes {
                                client_id: req.client_id,
                            },
                        );
                        AsyncDispatchOutcome::Deferred
                    }
                    KmtlOpcode::CreateSampler => {
                        let Some(&session_gen) = self.clients.get(&req.client_id) else {
                            let (h, e) =
                                Self::err_response(KmtlStatus::ErrPerm, "unknown client", out_cap);
                            return AsyncDispatchOutcome::Immediate(h, e);
                        };
                        let (_, inf_s, _, _) = self.inflight_graphics_quotas(req.client_id);
                        let count = self
                            .samplers
                            .values()
                            .filter(|s| s.client_id == req.client_id)
                            .count()
                            .saturating_add(inf_s);
                        if count >= KMTL_MAX_SAMPLERS_PER_CLIENT {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrNomem,
                                "sampler limit reached",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        if in_payload.len() != KmtlSamplerDesc::WIRE_LEN {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrInval,
                                "invalid sampler descriptor size",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        let Some(sd) = KmtlSamplerDesc::decode(in_payload) else {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrInval,
                                "malformed sampler descriptor",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        };
                        if let Err(msg) = validate_sampler_desc(&sd) {
                            let (h, e) = Self::err_response(KmtlStatus::ErrInval, msg, out_cap);
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        let handle = match self.peek_handle() {
                            Ok(h) => h,
                            Err((st, msg)) => {
                                let (h, e) = Self::err_response(st, msg, out_cap);
                                return AsyncDispatchOutcome::Immediate(h, e);
                            }
                        };
                        self.commit_handle();
                        self.enqueue_async_job(
                            head_index,
                            out_segs,
                            out_cap,
                            HostMetalOp::CreateSampler,
                            handle,
                            |buf| {
                                buf.extend_from_slice(in_payload);
                            },
                            PendingMetalAction::CreateSampler {
                                client_id: req.client_id,
                                session_gen,
                                handle,
                            },
                        );
                        AsyncDispatchOutcome::Deferred
                    }
                    KmtlOpcode::DestroySampler => {
                        let Some(&meta) = self.samplers.get(&req.handle) else {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrNoent,
                                "unknown sampler handle",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        };
                        if meta.client_id != req.client_id {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrNoent,
                                "unknown sampler handle",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        self.samplers.remove(&req.handle);
                        self.enqueue_async_job(
                            head_index,
                            out_segs,
                            out_cap,
                            HostMetalOp::DestroySampler,
                            req.handle,
                            |_| {},
                            PendingMetalAction::DestroySampler {
                                client_id: req.client_id,
                            },
                        );
                        AsyncDispatchOutcome::Deferred
                    }
                    KmtlOpcode::CreateDepthStencil => {
                        let Some(&session_gen) = self.clients.get(&req.client_id) else {
                            let (h, e) =
                                Self::err_response(KmtlStatus::ErrPerm, "unknown client", out_cap);
                            return AsyncDispatchOutcome::Immediate(h, e);
                        };
                        let (_, _, inf_ds, _) = self.inflight_graphics_quotas(req.client_id);
                        let count = self
                            .depth_stencils
                            .values()
                            .filter(|d| d.client_id == req.client_id)
                            .count()
                            .saturating_add(inf_ds);
                        if count >= KMTL_MAX_DEPTH_STENCILS_PER_CLIENT {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrNomem,
                                "depth-stencil state limit reached",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        if in_payload.len() != KmtlDepthStencilDesc::WIRE_LEN {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrInval,
                                "invalid depth-stencil descriptor size",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        let Some(dsd) = KmtlDepthStencilDesc::decode(in_payload) else {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrInval,
                                "malformed depth-stencil descriptor",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        };
                        if let Err(msg) = validate_depth_stencil_desc(&dsd) {
                            let (h, e) = Self::err_response(KmtlStatus::ErrInval, msg, out_cap);
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        let handle = match self.peek_handle() {
                            Ok(h) => h,
                            Err((st, msg)) => {
                                let (h, e) = Self::err_response(st, msg, out_cap);
                                return AsyncDispatchOutcome::Immediate(h, e);
                            }
                        };
                        self.commit_handle();
                        self.enqueue_async_job(
                            head_index,
                            out_segs,
                            out_cap,
                            HostMetalOp::CreateDepthStencil,
                            handle,
                            |buf| {
                                buf.extend_from_slice(in_payload);
                            },
                            PendingMetalAction::CreateDepthStencil {
                                client_id: req.client_id,
                                session_gen,
                                handle,
                            },
                        );
                        AsyncDispatchOutcome::Deferred
                    }
                    KmtlOpcode::DestroyDepthStencil => {
                        let Some(&meta) = self.depth_stencils.get(&req.handle) else {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrNoent,
                                "unknown depth-stencil handle",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        };
                        if meta.client_id != req.client_id {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrNoent,
                                "unknown depth-stencil handle",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        self.depth_stencils.remove(&req.handle);
                        self.enqueue_async_job(
                            head_index,
                            out_segs,
                            out_cap,
                            HostMetalOp::DestroyDepthStencil,
                            req.handle,
                            |_| {},
                            PendingMetalAction::DestroyDepthStencil {
                                client_id: req.client_id,
                            },
                        );
                        AsyncDispatchOutcome::Deferred
                    }
                    KmtlOpcode::CreateRenderPipeline => {
                        let Some(&session_gen) = self.clients.get(&req.client_id) else {
                            let (h, e) =
                                Self::err_response(KmtlStatus::ErrPerm, "unknown client", out_cap);
                            return AsyncDispatchOutcome::Immediate(h, e);
                        };
                        let (_, _, _, inf_rp) = self.inflight_graphics_quotas(req.client_id);
                        let count = self
                            .render_pipelines
                            .values()
                            .filter(|r| r.client_id == req.client_id)
                            .count()
                            .saturating_add(inf_rp);
                        if count >= KMTL_MAX_RENDER_PSOS_PER_CLIENT {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrNomem,
                                "render pipeline limit reached",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        let rpd = match KmtlRenderPipelineDesc::decode(in_payload) {
                            Ok(d) => d,
                            Err(msg) => {
                                let (h, e) = Self::err_response(KmtlStatus::ErrInval, msg, out_cap);
                                return AsyncDispatchOutcome::Immediate(h, e);
                            }
                        };
                        let Some(&vfn) = self.functions.get(&rpd.vertex_fn_handle) else {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrNoent,
                                "unknown vertex function handle",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        };
                        if vfn.client_id != req.client_id {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrNoent,
                                "unknown vertex function handle",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        if vfn.function_type != KMTL_FN_TYPE_VERTEX {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrInval,
                                "vertexFunction is not a vertex shader",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        if rpd.fragment_fn_handle != 0 {
                            let Some(&ffn) = self.functions.get(&rpd.fragment_fn_handle) else {
                                let (h, e) = Self::err_response(
                                    KmtlStatus::ErrNoent,
                                    "unknown fragment function handle",
                                    out_cap,
                                );
                                return AsyncDispatchOutcome::Immediate(h, e);
                            };
                            if ffn.client_id != req.client_id {
                                let (h, e) = Self::err_response(
                                    KmtlStatus::ErrNoent,
                                    "unknown fragment function handle",
                                    out_cap,
                                );
                                return AsyncDispatchOutcome::Immediate(h, e);
                            }
                            if ffn.function_type != KMTL_FN_TYPE_FRAGMENT {
                                let (h, e) = Self::err_response(
                                    KmtlStatus::ErrInval,
                                    "fragmentFunction is not a fragment shader",
                                    out_cap,
                                );
                                return AsyncDispatchOutcome::Immediate(h, e);
                            }
                        }
                        let handle = match self.peek_handle() {
                            Ok(h) => h,
                            Err((st, msg)) => {
                                let (h, e) = Self::err_response(st, msg, out_cap);
                                return AsyncDispatchOutcome::Immediate(h, e);
                            }
                        };
                        self.commit_handle();
                        self.enqueue_async_job(
                            head_index,
                            out_segs,
                            out_cap,
                            HostMetalOp::CreateRenderPipeline,
                            handle,
                            |buf| {
                                buf.extend_from_slice(&(in_payload.len() as u32).to_le_bytes());
                                buf.extend_from_slice(in_payload);
                            },
                            PendingMetalAction::CreateRenderPipeline {
                                client_id: req.client_id,
                                session_gen,
                                handle,
                            },
                        );
                        AsyncDispatchOutcome::Deferred
                    }
                    KmtlOpcode::DestroyRenderPipeline => {
                        let Some(&meta) = self.render_pipelines.get(&req.handle) else {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrNoent,
                                "unknown render pipeline handle",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        };
                        if meta.client_id != req.client_id {
                            let (h, e) = Self::err_response(
                                KmtlStatus::ErrNoent,
                                "unknown render pipeline handle",
                                out_cap,
                            );
                            return AsyncDispatchOutcome::Immediate(h, e);
                        }
                        self.render_pipelines.remove(&req.handle);
                        self.enqueue_async_job(
                            head_index,
                            out_segs,
                            out_cap,
                            HostMetalOp::DestroyRenderPipeline,
                            req.handle,
                            |_| {},
                            PendingMetalAction::DestroyRenderPipeline {
                                client_id: req.client_id,
                            },
                        );
                        AsyncDispatchOutcome::Deferred
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    fn flush_completed_inner(&mut self, queue: &mut VirtQueue, mem: &mut GuestRam) -> bool {
        let MetalMode::AsyncHost(ref mut a) = self.mode else {
            return false;
        };
        let mut raise_irq = false;
        while let Some(resp) = a.completed.pop_front() {
            let written = scatter_write(mem, &resp.out_segs, &resp.bytes);
            if queue.push_used(mem, resp.head_index, written) {
                raise_irq = true;
            }
        }
        raise_irq
    }
}

fn max_payload_for_opcode(op: KmtlOpcode) -> usize {
    match op {
        KmtlOpcode::CreateLibraryData => KMTL_MAX_LIB_BINARY_BYTES,
        KmtlOpcode::CreateLibrarySource => MAX_CREATE_LIB_SRC_PAYLOAD,
        KmtlOpcode::CreateFunction => MAX_CREATE_FUNC_PAYLOAD,
        KmtlOpcode::CommitCommandBuffer => KMTL_MAX_CMD_PAYLOAD,
        KmtlOpcode::CreateTexture => KmtlTextureDesc::WIRE_LEN,
        KmtlOpcode::TextureReplaceRegion => KMTL_MAX_IN_PAYLOAD,
        KmtlOpcode::TextureGetBytes => KmtlTexRegionReq::WIRE_LEN,
        KmtlOpcode::CreateSampler => KmtlSamplerDesc::WIRE_LEN,
        KmtlOpcode::CreateDepthStencil => KmtlDepthStencilDesc::WIRE_LEN,
        KmtlOpcode::CreateRenderPipeline => MAX_CREATE_RENDER_PSO_PAYLOAD,
        _ => 0,
    }
}

fn gather_read_range(
    mem: &GuestRam,
    segs: &[(u64, u32)],
    start_off: usize,
    dst: &mut [u8],
) -> bool {
    if dst.is_empty() {
        return true;
    }
    let Some(end_off) = start_off.checked_add(dst.len()) else {
        return false;
    };
    let mut cur = 0usize;
    let mut written = 0usize;
    for &(gpa, len) in segs {
        let seg_len = len as usize;
        let Some(seg_end) = cur.checked_add(seg_len) else {
            return false;
        };
        if seg_end > start_off && cur < end_off {
            let lo = start_off.max(cur);
            let hi = end_off.min(seg_end);
            let seg_skip = lo - cur;
            let take = hi - lo;
            let Some(addr) = gpa.checked_add(seg_skip as u64) else {
                return false;
            };
            if mem
                .read_slice(addr, &mut dst[written..written + take])
                .is_err()
            {
                return false;
            }
            written += take;
            if written == dst.len() {
                return true;
            }
        }
        cur = seg_end;
    }
    written == dst.len()
}

fn scatter_write(mem: &mut GuestRam, segs: &[(u64, u32)], data: &[u8]) -> u32 {
    let mut written = 0usize;
    for &(gpa, len) in segs {
        if written >= data.len() {
            break;
        }
        let chunk = (len as usize).min(data.len() - written);
        if chunk > 0 {
            if mem.write_slice(gpa, &data[written..written + chunk]).is_err() {
                break;
            }
            written += chunk;
        }
    }
    written as u32
}

impl VirtioDevice for VirtioMetal {
    fn pci_device_id(&self) -> u16 {
        KMTL_PCI_DEVICE_ID
    }

    fn pci_subsystem_id(&self) -> u16 {
        KMTL_VIRTIO_DEVICE_ID
    }

    fn pci_class_code(&self) -> u32 {
        KMTL_PCI_CLASS_CODE
    }

    fn features(&self) -> u64 {
        VIRTIO_F_VERSION_1 | VIRTIO_RING_F_INDIRECT_DESC
    }

    fn queue_max_sizes(&self) -> &[u16] {
        &[QUEUE_MAX_SIZE, QUEUE_MAX_SIZE]
    }

    fn read_config(&self, offset: u64, data: &mut [u8]) {
        for (i, b) in data.iter_mut().enumerate() {
            let idx = offset.saturating_add(i as u64);
            *b = usize::try_from(idx)
                .ok()
                .and_then(|u| self.dev_config.get(u).copied())
                .unwrap_or(0);
        }
    }

    fn process_queue(
        &mut self,
        queue_index: u16,
        queue: &mut VirtQueue,
        mem: &mut GuestRam,
    ) -> QueueOutcome {
        let budget = (queue.size() as usize).max(1);
        if queue_index != 0 {
            let mut raise_irq = false;
            for _ in 0..budget {
                match queue.pop_avail(mem) {
                    Ok(Some(chain)) => {
                        if queue.push_used(mem, chain.head_index, 0) {
                            raise_irq = true;
                        }
                    }
                    Ok(None) | Err(QueueError::NotReady) => break,
                    Err(_) => {
                        return QueueOutcome {
                            raise_irq,
                            needs_reset: true,
                        };
                    }
                }
            }
            return QueueOutcome {
                raise_irq,
                needs_reset: false,
            };
        }

        let mut raise_irq = self.flush_completed_inner(queue, mem);
        let is_async = matches!(self.mode, MetalMode::AsyncHost(_));

        for _ in 0..budget {
            if let MetalMode::AsyncHost(ref a) = self.mode {
                if a.in_flight.len() >= MAX_ASYNC_INFLIGHT {
                    break;
                }
            }
            let chain = match queue.pop_avail(mem) {
                Ok(Some(c)) => c,
                Ok(None) | Err(QueueError::NotReady) => break,
                Err(_) => {
                    return QueueOutcome {
                        raise_irq,
                        needs_reset: true,
                    };
                }
            };

            let mut total_read = 0usize;
            let mut total_write = 0usize;
            let mut read_segs = Vec::new();
            let mut out_segs = Vec::new();
            let mut bad_chain = false;

            for d in &chain.descriptors {
                if d.is_write() {
                    out_segs.push((d.addr, d.len));
                    total_write = total_write.saturating_add(d.len as usize);
                } else {
                    if !out_segs.is_empty() {
                        bad_chain = true;
                        break;
                    }
                    total_read = total_read.saturating_add(d.len as usize);
                    if total_read > KMTL_REQ_HDR_LEN + KMTL_MAX_IN_PAYLOAD {
                        bad_chain = true;
                        break;
                    }
                    read_segs.push((d.addr, d.len));
                }
            }

            if bad_chain || total_read < KMTL_REQ_HDR_LEN || total_write < KMTL_RESP_HDR_LEN {
                let err = KmtlRespHdr::err(KmtlStatus::ErrInval, 0).encode();
                let written = scatter_write(mem, &out_segs, &err);
                if queue.push_used(mem, chain.head_index, written) {
                    raise_irq = true;
                }
                continue;
            }

            let out_cap = (total_write - KMTL_RESP_HDR_LEN).min(KMTL_MAX_OUT_PAYLOAD);
            // Read and validate ONLY the 40-byte request header BEFORE allocating payload memory!
            let mut req_hdr_bytes = [0u8; KMTL_REQ_HDR_LEN];
            let parsed_req = if !gather_read_range(mem, &read_segs, 0, &mut req_hdr_bytes) {
                Err(Self::err_response(
                    KmtlStatus::ErrInval,
                    "failed reading request header",
                    out_cap,
                ))
            } else if let Some(req) = KmtlReqHdr::decode(&req_hdr_bytes) {
                if req.magic != KMTL_MAGIC || req.version != KMTL_PROTO_VERSION {
                    Err(Self::err_response(
                        KmtlStatus::ErrInval,
                        "bad magic or protocol version",
                        out_cap,
                    ))
                } else if let Some(op) = KmtlOpcode::from_u32(req.opcode) {
                    let payload_len = total_read - KMTL_REQ_HDR_LEN;
                    let max_for_op = max_payload_for_opcode(op);
                    if payload_len > max_for_op {
                        Err(Self::err_response(
                            KmtlStatus::ErrInval,
                            "request payload exceeds opcode limit",
                            out_cap,
                        ))
                    } else {
                        let mut in_payload = vec![0u8; payload_len];
                        if !gather_read_range(
                            mem,
                            &read_segs,
                            KMTL_REQ_HDR_LEN,
                            &mut in_payload,
                        ) {
                            Err(Self::err_response(
                                KmtlStatus::ErrInval,
                                "failed reading guest payload",
                                out_cap,
                            ))
                        } else {
                            Ok((req, in_payload))
                        }
                    }
                } else {
                    Err(Self::err_response(
                        KmtlStatus::ErrUnsupp,
                        "unsupported opcode",
                        out_cap,
                    ))
                }
            } else {
                Err(Self::err_response(
                    KmtlStatus::ErrInval,
                    "malformed request header",
                    out_cap,
                ))
            };

            let (resp_hdr, extra) = match parsed_req {
                Err(err_pair) => err_pair,
                Ok((req, in_payload)) => {
                    if is_async {
                        match self.dispatch_async_rpc(
                            &req,
                            &in_payload,
                            chain.head_index,
                            out_segs.clone(),
                            out_cap,
                        ) {
                            AsyncDispatchOutcome::Immediate(h, e) => (h, e),
                            AsyncDispatchOutcome::Deferred => continue,
                        }
                    } else {
                        self.handle_rpc(&req, &in_payload, out_cap)
                    }
                }
            };

            let mut combined = Vec::with_capacity(KMTL_RESP_HDR_LEN + extra.len());
            combined.extend_from_slice(&resp_hdr.encode());
            combined.extend_from_slice(&extra);
            let written = scatter_write(mem, &out_segs, &combined);
            if queue.push_used(mem, chain.head_index, written) {
                raise_irq = true;
            }
        }

        QueueOutcome {
            raise_irq,
            needs_reset: false,
        }
    }

    fn reset(&mut self) {
        self.clients.clear();
        self.closing_clients.clear();
        self.buffers.clear();
        self.libraries.clear();
        self.functions.clear();
        self.pipelines.clear();
        self.queues.clear();
        self.textures.clear();
        self.samplers.clear();
        self.depth_stencils.clear();
        self.render_pipelines.clear();
        self.next_handle = 1;
        self.total_lib_bytes = 0;
        self.pending_lib_bytes = 0;
        self.shm_alloc.reset();
        self.zero_shm_span(0, self.shm_size);
        match self.mode {
            MetalMode::Sync(ref mut backend) => backend.reset(),
            MetalMode::AsyncHost(ref mut a) => {
                a.reset_gen = a.reset_gen.wrapping_add(1).max(1);
                a.pending_to_host.clear();
                a.in_flight.clear();
                a.completed.clear();
            }
        }
    }

    fn snapshot_device_state_checked(&self) -> Result<VirtioDeviceSnapshot, String> {
        self.check_idle_for_snapshot()?;
        Ok(VirtioDeviceSnapshot::Metal(VirtioMetalSnapshot {
            shm_size: self.shm_size,
        }))
    }

    fn check_snapshot_idle(&self) -> Result<(), String> {
        self.check_idle_for_snapshot()
    }

    fn has_pending_metal_req(&self) -> bool {
        match self.mode {
            MetalMode::AsyncHost(ref a) => !a.pending_to_host.is_empty(),
            MetalMode::Sync(_) => false,
        }
    }

    fn has_pending_metal_completions(&self) -> bool {
        match self.mode {
            MetalMode::AsyncHost(ref a) => !a.completed.is_empty(),
            MetalMode::Sync(_) => false,
        }
    }

    fn take_metal_req(&mut self) -> Option<Vec<u8>> {
        match self.mode {
            MetalMode::AsyncHost(ref mut a) => a.pending_to_host.pop_front(),
            MetalMode::Sync(_) => None,
        }
    }

    fn metal_reset_gen(&self) -> u64 {
        match self.mode {
            MetalMode::AsyncHost(ref a) => a.reset_gen,
            MetalMode::Sync(_) => 0,
        }
    }

    fn complete_metal_req(
        &mut self,
        req_id: u64,
        status: i32,
        arg0: u64,
        arg1: u64,
        extra: &[u8],
    ) -> Result<(), String> {
        if req_id == 0 {
            return Ok(());
        }
        let job = {
            let MetalMode::AsyncHost(ref mut a) = self.mode else {
                return Err("VirtioMetal is not in async host mode".to_string());
            };
            match a.in_flight.remove(&req_id) {
                Some(j) if j.reset_gen == a.reset_gen => j,
                _ => return Ok(()), // Stale completion after reset; safely ignore.
            }
        };

        let cap = job.out_cap.min(KMTL_MAX_OUT_PAYLOAD);
        let extra_clamped = &extra[..extra.len().min(cap)];
        let is_ok = status == KmtlStatus::Ok as i32;
        let mut orphan_cleanup: Option<(HostMetalOp, u64)> = None;

        let (resp_hdr, resp_extra) = match job.action {
            PendingMetalAction::CreateBuffer {
                client_id,
                session_gen,
                handle,
                shm_offset,
                aligned_len,
            } => {
                if is_ok && self.clients.get(&client_id) == Some(&session_gen) {
                    self.buffers.insert(
                        handle,
                        BufferMeta {
                            client_id,
                            shm_offset,
                            aligned_len,
                        },
                    );
                    Self::ok_response(handle, shm_offset, aligned_len, Vec::new(), cap)
                } else {
                    self.zero_shm_span(shm_offset, aligned_len);
                    self.shm_alloc.free(shm_offset, aligned_len);
                    if is_ok {
                        orphan_cleanup = Some((HostMetalOp::DestroyBuffer, handle));
                        Self::err_response(KmtlStatus::ErrPerm, "client closed", cap)
                    } else {
                        (
                            KmtlRespHdr {
                                status,
                                extra_len: extra_clamped.len() as u32,
                                handle: 0,
                                arg0: 0,
                                arg1: 0,
                            },
                            extra_clamped.to_vec(),
                        )
                    }
                }
            }

            PendingMetalAction::DestroyBuffer {
                client_id: _,
                shm_offset,
                aligned_len,
            } => {
                self.zero_shm_span(shm_offset, aligned_len);
                self.shm_alloc.free(shm_offset, aligned_len);
                Self::ok_response(0, 0, 0, Vec::new(), cap)
            }

            PendingMetalAction::CreateLibraryData {
                client_id,
                session_gen,
                handle,
                byte_len,
            } => {
                self.pending_lib_bytes = self.pending_lib_bytes.saturating_sub(byte_len);
                if is_ok && self.clients.get(&client_id) == Some(&session_gen) {
                    self.libraries.insert(handle, LibraryMeta { client_id, byte_len });
                    self.total_lib_bytes = self.total_lib_bytes.saturating_add(byte_len);
                    // Preserve whole NUL-terminated kernel names if host output exceeded guest out_cap.
                    let clean_names = if extra.len() > cap || extra_clamped.last().is_some_and(|&b| b != 0) {
                        let cut = extra_clamped
                            .iter()
                            .rposition(|&b| b == 0)
                            .map_or(0, |i| i + 1);
                        &extra_clamped[..cut]
                    } else {
                        extra_clamped
                    };
                    Self::ok_response(handle, 0, 0, clean_names.to_vec(), cap)
                } else if is_ok {
                    orphan_cleanup = Some((HostMetalOp::DestroyLibrary, handle));
                    Self::err_response(KmtlStatus::ErrPerm, "client closed", cap)
                } else {
                    (
                        KmtlRespHdr {
                            status,
                            extra_len: extra_clamped.len() as u32,
                            handle: 0,
                            arg0: 0,
                            arg1: 0,
                        },
                        extra_clamped.to_vec(),
                    )
                }
            }

            PendingMetalAction::DestroyLibrary { .. }
            | PendingMetalAction::DestroyFunction { .. }
            | PendingMetalAction::DestroyPipeline { .. }
            | PendingMetalAction::DestroyQueue { .. }
            | PendingMetalAction::DestroyTexture { .. }
            | PendingMetalAction::DestroySampler { .. }
            | PendingMetalAction::DestroyDepthStencil { .. }
            | PendingMetalAction::DestroyRenderPipeline { .. } => {
                Self::ok_response(0, 0, 0, Vec::new(), cap)
            }

            PendingMetalAction::TextureReplaceRegion { .. } => {
                if is_ok {
                    Self::ok_response(0, 0, 0, Vec::new(), cap)
                } else {
                    (
                        KmtlRespHdr {
                            status,
                            extra_len: extra_clamped.len() as u32,
                            handle: 0,
                            arg0: 0,
                            arg1: 0,
                        },
                        extra_clamped.to_vec(),
                    )
                }
            }

            PendingMetalAction::TextureGetBytes { .. } => {
                if is_ok {
                    Self::ok_response(0, 0, 0, extra_clamped.to_vec(), cap)
                } else {
                    (
                        KmtlRespHdr {
                            status,
                            extra_len: extra_clamped.len() as u32,
                            handle: 0,
                            arg0: 0,
                            arg1: 0,
                        },
                        extra_clamped.to_vec(),
                    )
                }
            }

            PendingMetalAction::CreateTexture {
                client_id,
                session_gen,
                handle,
                storage_mode,
            } => {
                if is_ok && self.clients.get(&client_id) == Some(&session_gen) {
                    self.textures.insert(
                        handle,
                        TextureMeta {
                            client_id,
                            storage_mode,
                        },
                    );
                    Self::ok_response(handle, arg0, arg1, Vec::new(), cap)
                } else if is_ok {
                    orphan_cleanup = Some((HostMetalOp::DestroyTexture, handle));
                    Self::err_response(KmtlStatus::ErrPerm, "client closed", cap)
                } else {
                    (
                        KmtlRespHdr {
                            status,
                            extra_len: extra_clamped.len() as u32,
                            handle: 0,
                            arg0: 0,
                            arg1: 0,
                        },
                        extra_clamped.to_vec(),
                    )
                }
            }

            PendingMetalAction::CreateSampler {
                client_id,
                session_gen,
                handle,
            } => {
                if is_ok && self.clients.get(&client_id) == Some(&session_gen) {
                    self.samplers.insert(handle, ClientObjMeta { client_id });
                    Self::ok_response(handle, 0, 0, Vec::new(), cap)
                } else if is_ok {
                    orphan_cleanup = Some((HostMetalOp::DestroySampler, handle));
                    Self::err_response(KmtlStatus::ErrPerm, "client closed", cap)
                } else {
                    (
                        KmtlRespHdr {
                            status,
                            extra_len: extra_clamped.len() as u32,
                            handle: 0,
                            arg0: 0,
                            arg1: 0,
                        },
                        extra_clamped.to_vec(),
                    )
                }
            }

            PendingMetalAction::CreateDepthStencil {
                client_id,
                session_gen,
                handle,
            } => {
                if is_ok && self.clients.get(&client_id) == Some(&session_gen) {
                    self.depth_stencils
                        .insert(handle, ClientObjMeta { client_id });
                    Self::ok_response(handle, 0, 0, Vec::new(), cap)
                } else if is_ok {
                    orphan_cleanup = Some((HostMetalOp::DestroyDepthStencil, handle));
                    Self::err_response(KmtlStatus::ErrPerm, "client closed", cap)
                } else {
                    (
                        KmtlRespHdr {
                            status,
                            extra_len: extra_clamped.len() as u32,
                            handle: 0,
                            arg0: 0,
                            arg1: 0,
                        },
                        extra_clamped.to_vec(),
                    )
                }
            }

            PendingMetalAction::CreateRenderPipeline {
                client_id,
                session_gen,
                handle,
            } => {
                if is_ok && self.clients.get(&client_id) == Some(&session_gen) {
                    self.render_pipelines
                        .insert(handle, ClientObjMeta { client_id });
                    Self::ok_response(handle, 0, 0, Vec::new(), cap)
                } else if is_ok {
                    orphan_cleanup = Some((HostMetalOp::DestroyRenderPipeline, handle));
                    Self::err_response(KmtlStatus::ErrPerm, "client closed", cap)
                } else {
                    (
                        KmtlRespHdr {
                            status,
                            extra_len: extra_clamped.len() as u32,
                            handle: 0,
                            arg0: 0,
                            arg1: 0,
                        },
                        extra_clamped.to_vec(),
                    )
                }
            }

            PendingMetalAction::CreateFunction {
                client_id,
                session_gen,
                handle,
            } => {
                if is_ok && self.clients.get(&client_id) == Some(&session_gen) {
                    let fn_type = if arg0 == 0 {
                        KMTL_FN_TYPE_KERNEL
                    } else {
                        arg0 as u32
                    };
                    self.functions.insert(
                        handle,
                        FunctionMeta {
                            client_id,
                            function_type: fn_type,
                        },
                    );
                    Self::ok_response(handle, fn_type as u64, 0, Vec::new(), cap)
                } else if is_ok {
                    orphan_cleanup = Some((HostMetalOp::DestroyFunction, handle));
                    Self::err_response(KmtlStatus::ErrPerm, "client closed", cap)
                } else {
                    (
                        KmtlRespHdr {
                            status,
                            extra_len: extra_clamped.len() as u32,
                            handle: 0,
                            arg0: 0,
                            arg1: 0,
                        },
                        extra_clamped.to_vec(),
                    )
                }
            }

            PendingMetalAction::CreateComputePipeline {
                client_id,
                session_gen,
                handle,
            } => {
                if is_ok && self.clients.get(&client_id) == Some(&session_gen) {
                    let dev_max_tg = self.caps.max_threads_per_threadgroup[0];
                    let raw_max_tg = (arg0 & 0xFFFF_FFFF) as u32;
                    let raw_exec_w = (arg0 >> 32) as u32;
                    let max_tg = if raw_max_tg == 0 {
                        dev_max_tg
                    } else {
                        raw_max_tg.min(dev_max_tg).max(1)
                    };
                    let exec_w = if raw_exec_w == 0 {
                        self.caps.subgroup_size
                    } else {
                        raw_exec_w.clamp(1, 128)
                    };
                    self.pipelines.insert(
                        handle,
                        PipelineMeta {
                            client_id,
                            max_total_threads: max_tg,
                        },
                    );
                    let packed = (max_tg as u64) | ((exec_w as u64) << 32);
                    Self::ok_response(handle, packed, 0, Vec::new(), cap)
                } else if is_ok {
                    orphan_cleanup = Some((HostMetalOp::DestroyPipeline, handle));
                    Self::err_response(KmtlStatus::ErrPerm, "client closed", cap)
                } else {
                    (
                        KmtlRespHdr {
                            status,
                            extra_len: extra_clamped.len() as u32,
                            handle: 0,
                            arg0: 0,
                            arg1: 0,
                        },
                        extra_clamped.to_vec(),
                    )
                }
            }

            PendingMetalAction::Commit {
                client_id,
                session_gen,
                queue_handle,
                seq,
                wait_completed,
            } => {
                let timing = CommitTiming {
                    gpu_start_ns: arg0,
                    gpu_end_ns: arg1,
                };
                if self.clients.get(&client_id) == Some(&session_gen) {
                    if let Some(q) = self
                        .queues
                        .get_mut(&queue_handle)
                        .filter(|q| q.client_id == client_id)
                    {
                        q.completed_seq = q.completed_seq.max(seq);
                        if is_ok {
                            q.last_timing = timing;
                        }
                    }
                }
                if is_ok {
                    if wait_completed {
                        Self::ok_response(
                            0,
                            timing.gpu_start_ns,
                            timing.gpu_end_ns,
                            Vec::new(),
                            cap,
                        )
                    } else {
                        Self::ok_response(0, seq, 0, Vec::new(), cap)
                    }
                } else {
                    (
                        KmtlRespHdr {
                            status,
                            extra_len: extra_clamped.len() as u32,
                            handle: 0,
                            arg0: 0,
                            arg1: 0,
                        },
                        extra_clamped.to_vec(),
                    )
                }
            }

            PendingMetalAction::WaitQueue {
                client_id,
                session_gen,
                queue_handle,
                target_seq,
            } => {
                if is_ok {
                    let timing = CommitTiming {
                        gpu_start_ns: arg0,
                        gpu_end_ns: arg1,
                    };
                    if self.clients.get(&client_id) == Some(&session_gen) {
                        if let Some(q) = self
                            .queues
                            .get_mut(&queue_handle)
                            .filter(|q| q.client_id == client_id)
                        {
                            q.completed_seq = q.completed_seq.max(target_seq);
                            q.last_timing = timing;
                        }
                    }
                    Self::ok_response(0, timing.gpu_start_ns, timing.gpu_end_ns, Vec::new(), cap)
                } else {
                    (
                        KmtlRespHdr {
                            status,
                            extra_len: extra_clamped.len() as u32,
                            handle: 0,
                            arg0: 0,
                            arg1: 0,
                        },
                        extra_clamped.to_vec(),
                    )
                }
            }

            PendingMetalAction::ClientClose {
                client_id,
                shm_spans,
                reopen_client_id,
            } => {
                self.closing_clients.remove(&client_id);
                for (off, len) in shm_spans {
                    self.zero_shm_span(off, len);
                    self.shm_alloc.free(off, len);
                }
                if let Some(cid) = reopen_client_id {
                    let gen = self.alloc_client_gen();
                    self.clients.insert(cid, gen);
                    Self::ok_response(0, 0, 0, Vec::new(), cap)
                } else {
                    Self::ok_response(0, 0, 0, Vec::new(), cap)
                }
            }
        };

        let mut combined = Vec::with_capacity(KMTL_RESP_HDR_LEN + resp_extra.len());
        combined.extend_from_slice(&resp_hdr.encode());
        combined.extend_from_slice(&resp_extra);

        if let MetalMode::AsyncHost(ref mut a) = self.mode {
            if let Some((clean_op, clean_h)) = orphan_cleanup {
                a.pending_to_host
                    .push_back(encode_host_hdr(0, clean_op, clean_h));
            }
            a.completed.push_back(CompletedMetalResp {
                head_index: job.head_index,
                out_segs: job.out_segs,
                bytes: combined,
            });
        }
        Ok(())
    }

    fn flush_metal_completions(
        &mut self,
        queue: &mut VirtQueue,
        mem: &mut GuestRam,
    ) -> QueueOutcome {
        let mut raise_irq = self.flush_completed_inner(queue, mem);
        let more = self.process_queue(0, queue, mem);
        raise_irq |= more.raise_irq;
        QueueOutcome {
            raise_irq,
            needs_reset: more.needs_reset,
        }
    }
}
