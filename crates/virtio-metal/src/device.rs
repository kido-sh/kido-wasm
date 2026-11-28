//! Modern VirtIO-PCI Metal device implementing `kido_devices::virtio::VirtioDevice`.

use std::collections::{BTreeMap, BTreeSet};

use kido_devices::memory::GuestRam;
use kido_devices::pci::SharedMemoryRegion;
use kido_devices::virtio::queue::{QueueError, VirtQueue};
use kido_devices::virtio::{
    QueueOutcome, VirtioDevice, VIRTIO_F_VERSION_1, VIRTIO_RING_F_INDIRECT_DESC,
};

use crate::backend::{
    CommitTiming, CompileSourceRequest, DeviceCaps, FunctionConstant, MetalBackend,
};
use crate::proto::{
    align_up_u64, align_up_usize, KmtlCmd, KmtlCompileOpts, KmtlDeviceConfig, KmtlDeviceInfo,
    KmtlFuncConst, KmtlFunctionReq, KmtlMacro, KmtlOpcode, KmtlReqHdr, KmtlRespHdr, KmtlStatus,
    KMTL_COMMIT_WAIT_COMPLETED, KMTL_COMMIT_WAIT_SCHEDULED, KMTL_DEV_CFG_LEN, KMTL_MAGIC,
    KMTL_MAX_BUFFERS_PER_CLIENT, KMTL_MAX_BUFFER_SLOTS, KMTL_MAX_CLIENTS, KMTL_MAX_CMD_PAYLOAD,
    KMTL_MAX_DISPATCHES_PER_COMMIT, KMTL_MAX_FNS_PER_CLIENT, KMTL_MAX_FUNC_CONSTANTS,
    KMTL_MAX_IN_PAYLOAD, KMTL_MAX_LIBS_PER_CLIENT, KMTL_MAX_LIB_BINARY_BYTES,
    KMTL_MAX_LIB_SOURCE_BYTES, KMTL_MAX_MACROS, KMTL_MAX_OUT_PAYLOAD, KMTL_MAX_PSOS_PER_CLIENT,
    KMTL_MAX_QUEUES_PER_CLIENT, KMTL_PCI_CLASS_CODE, KMTL_PCI_DEVICE_ID, KMTL_PROTO_VERSION,
    KMTL_REQ_HDR_LEN, KMTL_RESP_HDR_LEN, KMTL_VIRTIO_DEVICE_ID,
};
use crate::shm_alloc::ShmAllocator;

const QUEUE_MAX_SIZE: u16 = 128;
const MAX_TOTAL_LIB_BYTES: usize = 64 * 1024 * 1024;
const MAX_LIB_BYTES_PER_CLIENT: usize = 32 * 1024 * 1024;
const MAX_MACRO_KEY_LEN: usize = 128;
const MAX_MACRO_VAL_LEN: usize = 4096;
const MAX_FUNC_NAME_LEN: usize = 127;
const MAX_CREATE_FUNC_PAYLOAD: usize = 64 * 1024;
const MAX_CREATE_LIB_SRC_PAYLOAD: usize = KMTL_MAX_LIB_SOURCE_BYTES + 4 * 1024 * 1024;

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
}

#[derive(Debug, Clone, Copy)]
struct PipelineMeta {
    client_id: u32,
    max_total_threads: u32,
}

#[derive(Debug, Clone, Copy)]
struct QueueMeta {
    client_id: u32,
    submitted_seq: u64,
    completed_seq: u64,
    last_timing: CommitTiming,
}

/// Platform-agnostic VirtIO-PCI Metal device backed by a 64-bit SHM region and a `MetalBackend`.
pub struct VirtioMetal {
    dev_config: [u8; KMTL_DEV_CFG_LEN],
    caps: DeviceCaps,
    shm: SharedMemoryRegion,
    shm_alloc: ShmAllocator,
    backend: Box<dyn MetalBackend>,
    next_handle: u64,
    total_lib_bytes: usize,
    clients: BTreeSet<u32>,
    buffers: BTreeMap<u64, BufferMeta>,
    libraries: BTreeMap<u64, LibraryMeta>,
    functions: BTreeMap<u64, FunctionMeta>,
    pipelines: BTreeMap<u64, PipelineMeta>,
    queues: BTreeMap<u64, QueueMeta>,
}

impl VirtioMetal {
    pub fn new(shm: SharedMemoryRegion, backend: Box<dyn MetalBackend>) -> Self {
        let mut caps = backend.caps();
        let shm_size = shm.size();
        caps.host_page_size = caps.host_page_size.max(16384);
        caps.max_buffer_length = caps.max_buffer_length.min(shm_size).max(16384).min(shm_size);
        caps.recommended_max_working_set_size =
            caps.recommended_max_working_set_size.min(shm_size);
        caps.min_buffer_offset_alignment = caps.min_buffer_offset_alignment.max(4);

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

        Self {
            dev_config: cfg.encode(),
            caps,
            shm_alloc: ShmAllocator::new(shm_size),
            shm,
            backend,
            next_handle: 1,
            total_lib_bytes: 0,
            clients: BTreeSet::new(),
            buffers: BTreeMap::new(),
            libraries: BTreeMap::new(),
            functions: BTreeMap::new(),
            pipelines: BTreeMap::new(),
            queues: BTreeMap::new(),
        }
    }

    pub fn shm(&self) -> &SharedMemoryRegion {
        &self.shm
    }

    pub fn backend(&self) -> &dyn MetalBackend {
        &*self.backend
    }

    pub fn backend_mut(&mut self) -> &mut dyn MetalBackend {
        &mut *self.backend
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
        let pending: Vec<(u64, u64)> = self
            .queues
            .iter()
            .filter(|(_, m)| m.client_id == client_id && m.completed_seq < m.submitted_seq)
            .map(|(&h, m)| (h, m.submitted_seq))
            .collect();
        for (qh, seq) in pending {
            if let Ok(t) = self.backend.wait_queue(qh, seq, &self.shm) {
                if let Some(q) = self.queues.get_mut(&qh) {
                    q.completed_seq = seq;
                    q.last_timing = t;
                }
            }
        }
    }

    fn zero_shm_span(&self, offset: u64, aligned_len: u64) {
        if let Ok(len) = usize::try_from(aligned_len) {
            let _ = self.shm.fill_bytes(offset, len, 0);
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
            self.backend.destroy_pipeline(h);
        }

        let f_handles: Vec<u64> = self
            .functions
            .iter()
            .filter(|(_, m)| m.client_id == client_id)
            .map(|(&h, _)| h)
            .collect();
        for h in f_handles {
            self.functions.remove(&h);
            self.backend.destroy_function(h);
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
                self.backend.destroy_library(h);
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
                self.backend.destroy_buffer(h);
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

    /// Dispatch a single decoded `kmtl_proto` RPC request.
    pub fn handle_rpc(
        &mut self,
        req: &KmtlReqHdr,
        in_payload: &[u8],
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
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
                    shm_aperture_bytes: self.shm.size(),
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
                if self.clients.contains(&req.client_id) {
                    self.close_client(req.client_id);
                }
                if self.clients.len() >= KMTL_MAX_CLIENTS {
                    return Self::err_response(
                        KmtlStatus::ErrNomem,
                        "client limit reached",
                        out_cap,
                    );
                }
                self.clients.insert(req.client_id);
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
        }
    }

    fn handle_create_buffer(
        &mut self,
        req: &KmtlReqHdr,
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        if !self.clients.contains(&req.client_id) {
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
            || aligned_len > self.shm.size()
            || aligned_len > self.caps.max_buffer_length
        {
            return Self::err_response(
                KmtlStatus::ErrNomem,
                "buffer exceeds GPU memory limit",
                out_cap,
            );
        }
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
        if self.shm.fill_bytes(shm_off, zero_len, 0).is_err() {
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
        if let Err(e) = self
            .backend
            .create_buffer(handle, shm_off, aligned_len, req_len)
        {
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
        self.backend.destroy_buffer(req.handle);
        Self::ok_response(0, 0, 0, Vec::new(), out_cap)
    }

    fn handle_create_library_source(
        &mut self,
        req: &KmtlReqHdr,
        in_payload: &[u8],
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        if !self.clients.contains(&req.client_id) {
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
        let names = match self.backend.create_library_source(handle, &compile_req) {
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
        if !self.clients.contains(&req.client_id) {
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
        let names = match self.backend.create_library_data(handle, in_payload) {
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
        self.backend.destroy_library(req.handle);
        Self::ok_response(0, 0, 0, Vec::new(), out_cap)
    }

    fn handle_create_function(
        &mut self,
        req: &KmtlReqHdr,
        in_payload: &[u8],
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        if !self.clients.contains(&req.client_id) {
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
        if let Err(e) = self
            .backend
            .create_function(handle, req.handle, name, &constants)
        {
            return Self::err_response(e.status, &e.message, out_cap);
        }
        self.commit_handle();
        self.functions.insert(
            handle,
            FunctionMeta {
                client_id: req.client_id,
            },
        );
        Self::ok_response(handle, 0, 0, Vec::new(), out_cap)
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
        self.backend.destroy_function(req.handle);
        Self::ok_response(0, 0, 0, Vec::new(), out_cap)
    }

    fn handle_create_pipeline(
        &mut self,
        req: &KmtlReqHdr,
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        if !self.clients.contains(&req.client_id) {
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
        let info = match self
            .backend
            .create_compute_pipeline(handle, req.handle, req_max_tg)
        {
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
        self.backend.destroy_pipeline(req.handle);
        Self::ok_response(0, 0, 0, Vec::new(), out_cap)
    }

    fn handle_create_queue(
        &mut self,
        req: &KmtlReqHdr,
        out_cap: usize,
    ) -> (KmtlRespHdr, Vec<u8>) {
        if !self.clients.contains(&req.client_id) {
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
            let _ = self
                .backend
                .wait_queue(req.handle, meta.submitted_seq, &self.shm);
        }
        self.queues.remove(&req.handle);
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
        let mut cur_pso: Option<PipelineMeta> = None;
        let mut bound_buf: [Option<BufferMeta>; KMTL_MAX_BUFFER_SLOTS as usize] =
            [None; KMTL_MAX_BUFFER_SLOTS as usize];
        let mut tg_mem = [0u32; KMTL_MAX_BUFFER_SLOTS as usize];
        let align = self.caps.min_buffer_offset_alignment;
        let max_groups = self.caps.max_workgroups_per_dimension as u64;
        let mut dispatch_count = 0usize;

        for cmd in cmds {
            match cmd {
                KmtlCmd::BeginCompute => {
                    if in_compute || in_blit {
                        return Err("nested command encoder");
                    }
                    in_compute = true;
                    cur_pso = None;
                    bound_buf = [None; KMTL_MAX_BUFFER_SLOTS as usize];
                    tg_mem = [0u32; KMTL_MAX_BUFFER_SLOTS as usize];
                }
                KmtlCmd::BeginBlit => {
                    if in_compute || in_blit {
                        return Err("nested command encoder");
                    }
                    in_blit = true;
                }
                KmtlCmd::EndEncoder => {
                    if !in_compute && !in_blit {
                        return Err("EndEncoder without active encoder");
                    }
                    in_compute = false;
                    in_blit = false;
                    cur_pso = None;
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
            }
        }
        if in_compute || in_blit {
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
        if !self.clients.contains(&req.client_id) {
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
        let timing = match self
            .backend
            .commit(req.handle, &cmds, &self.shm, wait_completed)
        {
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
        if !self.clients.contains(&req.client_id) {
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
            match self.backend.wait_queue(req.handle, target, &self.shm) {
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
}

fn max_payload_for_opcode(op: KmtlOpcode) -> usize {
    match op {
        KmtlOpcode::CreateLibraryData => KMTL_MAX_LIB_BINARY_BYTES,
        KmtlOpcode::CreateLibrarySource => MAX_CREATE_LIB_SRC_PAYLOAD,
        KmtlOpcode::CreateFunction => MAX_CREATE_FUNC_PAYLOAD,
        KmtlOpcode::CommitCommandBuffer => KMTL_MAX_CMD_PAYLOAD,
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

        let mut raise_irq = false;
        for _ in 0..budget {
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
            let (resp_hdr, extra) = if !gather_read_range(mem, &read_segs, 0, &mut req_hdr_bytes) {
                Self::err_response(
                    KmtlStatus::ErrInval,
                    "failed reading request header",
                    out_cap,
                )
            } else if let Some(req) = KmtlReqHdr::decode(&req_hdr_bytes) {
                if req.magic != KMTL_MAGIC || req.version != KMTL_PROTO_VERSION {
                    Self::err_response(
                        KmtlStatus::ErrInval,
                        "bad magic or protocol version",
                        out_cap,
                    )
                } else if let Some(op) = KmtlOpcode::from_u32(req.opcode) {
                    let payload_len = total_read - KMTL_REQ_HDR_LEN;
                    let max_for_op = max_payload_for_opcode(op);
                    if payload_len > max_for_op {
                        Self::err_response(
                            KmtlStatus::ErrInval,
                            "request payload exceeds opcode limit",
                            out_cap,
                        )
                    } else {
                        let mut in_payload = vec![0u8; payload_len];
                        if !gather_read_range(
                            mem,
                            &read_segs,
                            KMTL_REQ_HDR_LEN,
                            &mut in_payload,
                        ) {
                            Self::err_response(
                                KmtlStatus::ErrInval,
                                "failed reading guest payload",
                                out_cap,
                            )
                        } else {
                            self.handle_rpc(&req, &in_payload, out_cap)
                        }
                    }
                } else {
                    Self::err_response(KmtlStatus::ErrUnsupp, "unsupported opcode", out_cap)
                }
            } else {
                Self::err_response(KmtlStatus::ErrInval, "malformed request header", out_cap)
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
        self.buffers.clear();
        self.libraries.clear();
        self.functions.clear();
        self.pipelines.clear();
        self.queues.clear();
        self.next_handle = 1;
        self.total_lib_bytes = 0;
        self.shm_alloc.reset();
        self.zero_shm_span(0, self.shm.size());
        self.backend.reset();
    }
}
