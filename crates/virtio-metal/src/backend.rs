//! Platform-agnostic backend trait for VirtIO-Metal (WebGPU JS bridge, wgpu, or mock).

use std::collections::{BTreeMap, BTreeSet};

use kido_devices::pci::SharedMemoryRegion;

use crate::proto::{
    KmtlCmd, KmtlMacro, KmtlStatus, KMTL_FAM_COMMON1, KMTL_FAM_COMMON2, KMTL_FAM_COMMON3,
    KMTL_FAM_METAL3, KMTL_FEAT_NATIVE_METALLIB, KMTL_FEAT_UNIFIED_MEMORY,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendError {
    pub status: KmtlStatus,
    pub message: String,
}

impl BackendError {
    pub fn new(status: KmtlStatus, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceCaps {
    pub name: String,
    pub registry_id: u64,
    pub max_buffer_length: u64,
    pub recommended_max_working_set_size: u64,
    pub gpu_family_mask: u64,
    pub max_threads_per_threadgroup: [u32; 3],
    pub max_threadgroup_memory_length: u32,
    pub host_page_size: u32,
    pub flags: u32,
    pub subgroup_size: u32,
    pub min_buffer_offset_alignment: u64,
    pub max_workgroups_per_dimension: u32,
}

impl Default for DeviceCaps {
    fn default() -> Self {
        Self {
            name: "kido WebGPU Virtual Metal GPU".to_string(),
            registry_id: 0x1af4_1090,
            max_buffer_length: 256 * 1024 * 1024,
            recommended_max_working_set_size: 256 * 1024 * 1024,
            gpu_family_mask: KMTL_FAM_COMMON1
                | KMTL_FAM_COMMON2
                | KMTL_FAM_COMMON3
                | KMTL_FAM_METAL3,
            max_threads_per_threadgroup: [256, 256, 64],
            max_threadgroup_memory_length: 16384,
            host_page_size: 16384,
            flags: KMTL_FEAT_UNIFIED_MEMORY | KMTL_FEAT_NATIVE_METALLIB,
            subgroup_size: 32,
            min_buffer_offset_alignment: 256,
            max_workgroups_per_dimension: 65535,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileSourceRequest {
    pub fast_math: bool,
    pub language_version: u32,
    pub source: String,
    pub macros: Vec<KmtlMacro>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionConstant {
    pub index: u32,
    pub data_type: u32,
    pub value: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FunctionInfo {
    pub binding_mask: u32,
    pub readonly_mask: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineInfo {
    pub max_total_threads_per_threadgroup: u32,
    pub thread_execution_width: u32,
    pub binding_mask: u32,
    pub readonly_mask: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CommitTiming {
    pub gpu_start_ns: u64,
    pub gpu_end_ns: u64,
}

/// Abstract GPU execution backend invoked by `VirtioMetal` after wire validation.
pub trait MetalBackend: Send {
    fn caps(&self) -> DeviceCaps;

    fn client_open(&mut self, _client_id: u32) -> Result<(), BackendError> {
        Ok(())
    }

    fn create_buffer(
        &mut self,
        handle: u64,
        shm_offset: u64,
        aligned_len: u64,
        requested_len: u64,
    ) -> Result<(), BackendError>;

    fn destroy_buffer(&mut self, handle: u64);

    fn create_library_source(
        &mut self,
        handle: u64,
        req: &CompileSourceRequest,
    ) -> Result<Vec<String>, BackendError>;

    fn create_library_data(
        &mut self,
        handle: u64,
        data: &[u8],
    ) -> Result<Vec<String>, BackendError>;

    fn destroy_library(&mut self, handle: u64);

    fn create_function(
        &mut self,
        handle: u64,
        lib_handle: u64,
        name: &str,
        constants: &[FunctionConstant],
    ) -> Result<FunctionInfo, BackendError>;

    fn destroy_function(&mut self, handle: u64);

    fn create_compute_pipeline(
        &mut self,
        handle: u64,
        fn_handle: u64,
        max_total_threads: u32,
    ) -> Result<PipelineInfo, BackendError>;

    fn destroy_pipeline(&mut self, handle: u64);

    fn commit(
        &mut self,
        queue_handle: u64,
        commands: &[KmtlCmd],
        shm: &SharedMemoryRegion,
        wait_completed: bool,
    ) -> Result<CommitTiming, BackendError>;

    fn wait_queue(
        &mut self,
        queue_handle: u64,
        target_seq: u64,
        shm: &SharedMemoryRegion,
    ) -> Result<CommitTiming, BackendError>;

    fn reset(&mut self);
}

#[derive(Debug, Clone)]
struct MockBuffer {
    shm_offset: u64,
    aligned_len: u64,
}

/// Deterministic in-memory mock backend that records compute dispatches and executes blit ops on SHM.
#[derive(Debug, Default)]
pub struct MockMetalBackend {
    pub caps: DeviceCaps,
    buffers: BTreeMap<u64, MockBuffer>,
    libraries: BTreeMap<u64, Vec<String>>,
    functions: BTreeMap<u64, (String, Vec<FunctionConstant>)>,
    pipelines: BTreeMap<u64, u64>,
    pub committed_batches: Vec<(u64, Vec<KmtlCmd>)>,
    clock_ns: u64,
}

impl MockMetalBackend {
    pub fn new(caps: DeviceCaps) -> Self {
        Self {
            caps,
            ..Self::default()
        }
    }
}

impl MetalBackend for MockMetalBackend {
    fn caps(&self) -> DeviceCaps {
        self.caps.clone()
    }

    fn create_buffer(
        &mut self,
        handle: u64,
        shm_offset: u64,
        aligned_len: u64,
        _requested_len: u64,
    ) -> Result<(), BackendError> {
        self.buffers.insert(
            handle,
            MockBuffer {
                shm_offset,
                aligned_len,
            },
        );
        Ok(())
    }

    fn destroy_buffer(&mut self, handle: u64) {
        self.buffers.remove(&handle);
    }

    fn create_library_source(
        &mut self,
        handle: u64,
        req: &CompileSourceRequest,
    ) -> Result<Vec<String>, BackendError> {
        const MAX_MOCK_KERNELS: usize = 1024;
        let mut seen = BTreeSet::new();
        let mut names = Vec::new();
        for token in req.source.split("kernel void ").skip(1) {
            if names.len() >= MAX_MOCK_KERNELS {
                break;
            }
            let name: String = token
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() && seen.insert(name.clone()) {
                names.push(name);
            }
        }
        self.libraries.insert(handle, names.clone());
        Ok(names)
    }

    fn create_library_data(
        &mut self,
        handle: u64,
        data: &[u8],
    ) -> Result<Vec<String>, BackendError> {
        if data.len() < 4 || &data[..4] != b"MTLB" {
            return Err(BackendError::new(
                KmtlStatus::ErrCompile,
                "invalid metallib magic",
            ));
        }
        let names = vec!["mock_kernel".to_string()];
        self.libraries.insert(handle, names.clone());
        Ok(names)
    }

    fn destroy_library(&mut self, handle: u64) {
        self.libraries.remove(&handle);
    }

    fn create_function(
        &mut self,
        handle: u64,
        lib_handle: u64,
        name: &str,
        constants: &[FunctionConstant],
    ) -> Result<FunctionInfo, BackendError> {
        let Some(names) = self.libraries.get(&lib_handle) else {
            return Err(BackendError::new(
                KmtlStatus::ErrNoent,
                "unknown library handle",
            ));
        };
        if !names.iter().any(|n| n == name) {
            return Err(BackendError::new(
                KmtlStatus::ErrNoent,
                format!("kernel '{name}' not found in library"),
            ));
        }
        self.functions
            .insert(handle, (name.to_string(), constants.to_vec()));
        Ok(FunctionInfo {
            binding_mask: 0b111,
            readonly_mask: 0b011,
        })
    }

    fn destroy_function(&mut self, handle: u64) {
        self.functions.remove(&handle);
    }

    fn create_compute_pipeline(
        &mut self,
        handle: u64,
        fn_handle: u64,
        max_total_threads: u32,
    ) -> Result<PipelineInfo, BackendError> {
        if !self.functions.contains_key(&fn_handle) {
            return Err(BackendError::new(
                KmtlStatus::ErrNoent,
                "unknown function handle",
            ));
        }
        self.pipelines.insert(handle, fn_handle);
        let max_tg = if max_total_threads == 0 {
            self.caps.max_threads_per_threadgroup[0]
        } else {
            max_total_threads.min(self.caps.max_threads_per_threadgroup[0])
        };
        Ok(PipelineInfo {
            max_total_threads_per_threadgroup: max_tg,
            thread_execution_width: self.caps.subgroup_size,
            binding_mask: 0b111,
            readonly_mask: 0b011,
        })
    }

    fn destroy_pipeline(&mut self, handle: u64) {
        self.pipelines.remove(&handle);
    }

    fn commit(
        &mut self,
        queue_handle: u64,
        commands: &[KmtlCmd],
        shm: &SharedMemoryRegion,
        _wait_completed: bool,
    ) -> Result<CommitTiming, BackendError> {
        for cmd in commands {
            match cmd {
                KmtlCmd::BlitCopyBuffer {
                    src_handle,
                    src_offset,
                    dst_handle,
                    dst_offset,
                    size,
                } => {
                    let src = self.buffers.get(src_handle).ok_or_else(|| {
                        BackendError::new(KmtlStatus::ErrInval, "unknown blit src buffer")
                    })?;
                    let dst = self.buffers.get(dst_handle).ok_or_else(|| {
                        BackendError::new(KmtlStatus::ErrInval, "unknown blit dst buffer")
                    })?;
                    if src_offset.checked_add(*size).is_none_or(|e| e > src.aligned_len)
                        || dst_offset.checked_add(*size).is_none_or(|e| e > dst.aligned_len)
                    {
                        return Err(BackendError::new(
                            KmtlStatus::ErrInval,
                            "blit copy out of buffer bounds",
                        ));
                    }
                    let len = usize::try_from(*size)
                        .map_err(|_| BackendError::new(KmtlStatus::ErrInval, "blit size overflow"))?;
                    let s_off = src.shm_offset.checked_add(*src_offset).ok_or_else(|| {
                        BackendError::new(KmtlStatus::ErrInval, "blit src shm overflow")
                    })?;
                    let d_off = dst.shm_offset.checked_add(*dst_offset).ok_or_else(|| {
                        BackendError::new(KmtlStatus::ErrInval, "blit dst shm overflow")
                    })?;
                    shm.copy_within(s_off, d_off, len)
                        .map_err(|e| BackendError::new(KmtlStatus::ErrIo, e))?;
                }
                KmtlCmd::BlitFillBuffer {
                    dst_handle,
                    offset,
                    size,
                    value,
                } => {
                    let dst = self.buffers.get(dst_handle).ok_or_else(|| {
                        BackendError::new(KmtlStatus::ErrInval, "unknown blit dst buffer")
                    })?;
                    if offset.checked_add(*size).is_none_or(|e| e > dst.aligned_len) {
                        return Err(BackendError::new(
                            KmtlStatus::ErrInval,
                            "blit fill out of buffer bounds",
                        ));
                    }
                    let len = usize::try_from(*size)
                        .map_err(|_| BackendError::new(KmtlStatus::ErrInval, "fill size overflow"))?;
                    let d_off = dst.shm_offset.checked_add(*offset).ok_or_else(|| {
                        BackendError::new(KmtlStatus::ErrInval, "blit fill shm overflow")
                    })?;
                    shm.fill_bytes(d_off, len, *value)
                        .map_err(|e| BackendError::new(KmtlStatus::ErrIo, e))?;
                }
                _ => {}
            }
        }
        const MAX_RECORDED_BATCHES: usize = 256;
        if self.committed_batches.len() >= MAX_RECORDED_BATCHES {
            self.committed_batches.remove(0);
        }
        self.committed_batches.push((queue_handle, commands.to_vec()));
        let start = self.clock_ns;
        self.clock_ns = self.clock_ns.saturating_add(1_000);
        Ok(CommitTiming {
            gpu_start_ns: start,
            gpu_end_ns: self.clock_ns,
        })
    }

    fn wait_queue(
        &mut self,
        _queue_handle: u64,
        _target_seq: u64,
        _shm: &SharedMemoryRegion,
    ) -> Result<CommitTiming, BackendError> {
        Ok(CommitTiming {
            gpu_start_ns: self.clock_ns.saturating_sub(1_000),
            gpu_end_ns: self.clock_ns,
        })
    }

    fn reset(&mut self) {
        self.buffers.clear();
        self.libraries.clear();
        self.functions.clear();
        self.pipelines.clear();
        self.committed_batches.clear();
    }
}

/// Fallback backend attached when restoring a VirtIO-Metal snapshot without WebGPU.
#[derive(Debug, Clone)]
pub struct UnavailableMetalBackend {
    caps: DeviceCaps,
    reason: String,
}

impl UnavailableMetalBackend {
    pub fn new(reason: impl Into<String>) -> Self {
        let caps = DeviceCaps {
            name: "WebGPU Unavailable".to_string(),
            ..DeviceCaps::default()
        };
        Self {
            caps,
            reason: reason.into(),
        }
    }

    fn err(&self) -> BackendError {
        BackendError::new(KmtlStatus::ErrUnsupp, self.reason.clone())
    }
}

impl MetalBackend for UnavailableMetalBackend {
    fn caps(&self) -> DeviceCaps {
        self.caps.clone()
    }

    fn client_open(&mut self, _client_id: u32) -> Result<(), BackendError> {
        Err(self.err())
    }

    fn create_buffer(
        &mut self,
        _handle: u64,
        _shm_offset: u64,
        _aligned_len: u64,
        _requested_len: u64,
    ) -> Result<(), BackendError> {
        Err(self.err())
    }

    fn destroy_buffer(&mut self, _handle: u64) {}

    fn create_library_source(
        &mut self,
        _handle: u64,
        _req: &CompileSourceRequest,
    ) -> Result<Vec<String>, BackendError> {
        Err(self.err())
    }

    fn create_library_data(
        &mut self,
        _handle: u64,
        _data: &[u8],
    ) -> Result<Vec<String>, BackendError> {
        Err(self.err())
    }

    fn destroy_library(&mut self, _handle: u64) {}

    fn create_function(
        &mut self,
        _handle: u64,
        _lib_handle: u64,
        _name: &str,
        _constants: &[FunctionConstant],
    ) -> Result<FunctionInfo, BackendError> {
        Err(self.err())
    }

    fn destroy_function(&mut self, _handle: u64) {}

    fn create_compute_pipeline(
        &mut self,
        _handle: u64,
        _fn_handle: u64,
        _max_total_threads: u32,
    ) -> Result<PipelineInfo, BackendError> {
        Err(self.err())
    }

    fn destroy_pipeline(&mut self, _handle: u64) {}

    fn commit(
        &mut self,
        _queue_handle: u64,
        _commands: &[KmtlCmd],
        _shm: &SharedMemoryRegion,
        _wait_completed: bool,
    ) -> Result<CommitTiming, BackendError> {
        Err(self.err())
    }

    fn wait_queue(
        &mut self,
        _queue_handle: u64,
        _target_seq: u64,
        _shm: &SharedMemoryRegion,
    ) -> Result<CommitTiming, BackendError> {
        Err(self.err())
    }

    fn reset(&mut self) {}
}
