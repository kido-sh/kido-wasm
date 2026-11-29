//! Platform-agnostic backend trait for VirtIO-Metal (WebGPU JS bridge, wgpu, or mock).

use std::collections::{BTreeMap, BTreeSet};

use kido_devices::pci::SharedMemoryRegion;

use crate::graphics_proto::{
    clamp_surface_drawable_count, KmtlDepthStencilDesc, KmtlRenderPipelineDesc, KmtlSamplerDesc,
    KmtlSurfaceDesc, KmtlSurfaceInfo, KmtlTexRegionReq, KmtlTextureDesc, TextureInfo,
    KMTL_FN_TYPE_FRAGMENT, KMTL_FN_TYPE_KERNEL, KMTL_FN_TYPE_VERTEX,
    KMTL_SURFACE_FLAG_FRAMEBUFFER_ONLY, KMTL_TEX_DESC_FLAG_VIEW,
};
use crate::proto::{
    KmtlCmd, KmtlMacro, KmtlStatus, KMTL_FAM_COMMON1, KMTL_FAM_COMMON2, KMTL_FAM_COMMON3,
    KMTL_FAM_METAL3, KMTL_FEAT_DISPLAY, KMTL_FEAT_GRAPHICS, KMTL_FEAT_NATIVE_METALLIB,
    KMTL_FEAT_UNIFIED_MEMORY,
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
            flags: KMTL_FEAT_UNIFIED_MEMORY
                | KMTL_FEAT_NATIVE_METALLIB
                | KMTL_FEAT_GRAPHICS
                | KMTL_FEAT_DISPLAY,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FunctionInfo {
    pub binding_mask: u32,
    pub readonly_mask: u32,
    pub function_type: u32,
}

impl Default for FunctionInfo {
    fn default() -> Self {
        Self {
            binding_mask: 0,
            readonly_mask: 0,
            function_type: KMTL_FN_TYPE_KERNEL,
        }
    }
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

    // Stage G1 graphics methods (default ErrUnsupp for compute-only backends).
    fn create_texture(
        &mut self,
        _handle: u64,
        _desc: &KmtlTextureDesc,
    ) -> Result<TextureInfo, BackendError> {
        Err(BackendError::new(
            KmtlStatus::ErrUnsupp,
            "graphics textures not supported by this backend",
        ))
    }

    fn destroy_texture(&mut self, _handle: u64) {}

    fn texture_replace_region(
        &mut self,
        _handle: u64,
        _req: &KmtlTexRegionReq,
        _data: &[u8],
    ) -> Result<(), BackendError> {
        Err(BackendError::new(
            KmtlStatus::ErrUnsupp,
            "graphics textures not supported by this backend",
        ))
    }

    fn texture_get_bytes(
        &mut self,
        _handle: u64,
        _req: &KmtlTexRegionReq,
    ) -> Result<Vec<u8>, BackendError> {
        Err(BackendError::new(
            KmtlStatus::ErrUnsupp,
            "graphics textures not supported by this backend",
        ))
    }

    fn create_sampler(
        &mut self,
        _handle: u64,
        _desc: &KmtlSamplerDesc,
    ) -> Result<(), BackendError> {
        Err(BackendError::new(
            KmtlStatus::ErrUnsupp,
            "graphics samplers not supported by this backend",
        ))
    }

    fn destroy_sampler(&mut self, _handle: u64) {}

    fn create_depth_stencil(
        &mut self,
        _handle: u64,
        _desc: &KmtlDepthStencilDesc,
    ) -> Result<(), BackendError> {
        Err(BackendError::new(
            KmtlStatus::ErrUnsupp,
            "graphics depth-stencil states not supported by this backend",
        ))
    }

    fn destroy_depth_stencil(&mut self, _handle: u64) {}

    fn create_render_pipeline(
        &mut self,
        _handle: u64,
        _desc: &KmtlRenderPipelineDesc,
    ) -> Result<(), BackendError> {
        Err(BackendError::new(
            KmtlStatus::ErrUnsupp,
            "graphics render pipelines not supported by this backend",
        ))
    }

    fn destroy_render_pipeline(&mut self, _handle: u64) {}

    // Stage G2 display presentation methods (default ErrUnsupp for headless backends).
    fn create_surface(
        &mut self,
        _handle: u64,
        _desc: &KmtlSurfaceDesc,
        _tex_handles: &[u64],
    ) -> Result<KmtlSurfaceInfo, BackendError> {
        Err(BackendError::new(
            KmtlStatus::ErrUnsupp,
            "display presentation not supported by this backend",
        ))
    }

    fn destroy_surface(&mut self, _handle: u64) {}

    fn configure_surface(
        &mut self,
        _handle: u64,
        _desc: &KmtlSurfaceDesc,
        _new_tex_handles: &[u64],
        _old_tex_handles: &[u64],
    ) -> Result<KmtlSurfaceInfo, BackendError> {
        Err(BackendError::new(
            KmtlStatus::ErrUnsupp,
            "display presentation not supported by this backend",
        ))
    }

    fn present_drawable(
        &mut self,
        _surface_handle: u64,
        _tex_handle: u64,
        _drawable_id: u64,
        _flags: u32,
        _target_time_ns: u64,
        _min_duration_ns: u64,
    ) -> Result<(u64, u32), BackendError> {
        Err(BackendError::new(
            KmtlStatus::ErrUnsupp,
            "display presentation not supported by this backend",
        ))
    }

    fn reset(&mut self);
}

#[derive(Debug, Clone)]
struct MockBuffer {
    shm_offset: u64,
    aligned_len: u64,
}

#[derive(Debug, Clone)]
struct MockTexture {
    desc: KmtlTextureDesc,
    bytes: Vec<u8>,
}

/// Deterministic in-memory mock backend that records compute/render commands and executes blit ops on SHM.
#[derive(Debug, Default)]
pub struct MockMetalBackend {
    pub caps: DeviceCaps,
    buffers: BTreeMap<u64, MockBuffer>,
    libraries: BTreeMap<u64, BTreeMap<String, u32>>,
    functions: BTreeMap<u64, (String, u32, Vec<FunctionConstant>)>,
    pipelines: BTreeMap<u64, u64>,
    textures: BTreeMap<u64, MockTexture>,
    samplers: BTreeSet<u64>,
    depth_stencils: BTreeSet<u64>,
    render_pipelines: BTreeSet<u64>,
    surfaces: BTreeMap<u64, (KmtlSurfaceInfo, Vec<u64>)>,
    pub presented_drawables: Vec<(u64, u64, u64, u32)>,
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
        let mut fn_types = BTreeMap::new();
        let mut names = Vec::new();
        let mut add_fn = |name: String, ftype: u32| {
            if !name.is_empty() && names.len() < MAX_MOCK_KERNELS && !fn_types.contains_key(&name) {
                fn_types.insert(name.clone(), ftype);
                names.push(name);
            }
        };
        for (marker, ftype) in [
            ("kernel void ", KMTL_FN_TYPE_KERNEL),
            ("vertex ", KMTL_FN_TYPE_VERTEX),
            ("fragment ", KMTL_FN_TYPE_FRAGMENT),
        ] {
            for token in req.source.split(marker).skip(1) {
                // Skip return type for MSL vertex/fragment signatures if present (e.g. `vertex float4 vs_main(`).
                let ident_src = if ftype == KMTL_FN_TYPE_KERNEL {
                    token
                } else if let Some(paren) = token.find('(') {
                    token[..paren]
                        .split_whitespace()
                        .last()
                        .unwrap_or("")
                } else {
                    ""
                };
                let name: String = ident_src
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                add_fn(name, ftype);
            }
        }
        // Also support WGSL `@vertex fn name`, `@fragment fn name`, `@compute ... fn name`.
        for (attr, ftype) in [
            ("@vertex", KMTL_FN_TYPE_VERTEX),
            ("@fragment", KMTL_FN_TYPE_FRAGMENT),
            ("@compute", KMTL_FN_TYPE_KERNEL),
        ] {
            for chunk in req.source.split(attr).skip(1) {
                if let Some(after_fn) = chunk.split("fn ").nth(1) {
                    let name: String = after_fn
                        .trim_start()
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    add_fn(name, ftype);
                }
            }
        }
        self.libraries.insert(handle, fn_types);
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
        let mut fn_types = BTreeMap::new();
        fn_types.insert("mock_kernel".to_string(), KMTL_FN_TYPE_KERNEL);
        let names = vec!["mock_kernel".to_string()];
        self.libraries.insert(handle, fn_types);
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
        let Some(&ftype) = names.get(name) else {
            return Err(BackendError::new(
                KmtlStatus::ErrNoent,
                format!("function '{name}' not found in library"),
            ));
        };
        self.functions
            .insert(handle, (name.to_string(), ftype, constants.to_vec()));
        Ok(FunctionInfo {
            binding_mask: 0b111,
            readonly_mask: 0b011,
            function_type: ftype,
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

    fn create_texture(
        &mut self,
        handle: u64,
        desc: &KmtlTextureDesc,
    ) -> Result<TextureInfo, BackendError> {
        let effective = if (desc.flags & KMTL_TEX_DESC_FLAG_VIEW) != 0 {
            let parent = self.textures.get(&desc.parent_handle).ok_or_else(|| {
                BackendError::new(KmtlStatus::ErrNoent, "unknown parent texture handle")
            })?;
            let mut d = parent.desc;
            d.texture_type = desc.texture_type;
            d.pixel_format = desc.pixel_format;
            d.mipmap_level_count = desc.level_count;
            d
        } else {
            *desc
        };
        let bpp: usize = match effective.pixel_format {
            1 | 10..=14 | 253 => 1,
            20..=25 | 30..=34 | 250 => 2,
            103..=105 | 110..=115 | 260 => 8,
            123..=125 => 16,
            _ => 4,
        };
        let alloc_size = (effective.width as usize)
            .saturating_mul(effective.height as usize)
            .saturating_mul(effective.depth as usize)
            .saturating_mul(effective.array_length.max(1) as usize)
            .saturating_mul(bpp);
        let stored_len = alloc_size.min(4 * 1024 * 1024);
        self.textures.insert(
            handle,
            MockTexture {
                desc: effective,
                bytes: vec![0u8; stored_len],
            },
        );
        Ok(TextureInfo {
            allocated_size: alloc_size as u64,
            mipmap_level_count: effective.mipmap_level_count.max(1),
            sample_count: effective.sample_count.max(1),
        })
    }

    fn destroy_texture(&mut self, handle: u64) {
        self.textures.remove(&handle);
    }

    fn texture_replace_region(
        &mut self,
        handle: u64,
        req: &KmtlTexRegionReq,
        data: &[u8],
    ) -> Result<(), BackendError> {
        let tex = self.textures.get_mut(&handle).ok_or_else(|| {
            BackendError::new(KmtlStatus::ErrNoent, "unknown texture handle")
        })?;
        let copy_len = (req.data_len as usize).min(data.len()).min(tex.bytes.len());
        tex.bytes[..copy_len].copy_from_slice(&data[..copy_len]);
        Ok(())
    }

    fn texture_get_bytes(
        &mut self,
        handle: u64,
        req: &KmtlTexRegionReq,
    ) -> Result<Vec<u8>, BackendError> {
        let tex = self.textures.get(&handle).ok_or_else(|| {
            BackendError::new(KmtlStatus::ErrNoent, "unknown texture handle")
        })?;
        let need = usize::try_from(req.data_len)
            .map_err(|_| BackendError::new(KmtlStatus::ErrInval, "getBytes size overflow"))?;
        let mut out = vec![0u8; need];
        let copy_len = need.min(tex.bytes.len());
        out[..copy_len].copy_from_slice(&tex.bytes[..copy_len]);
        Ok(out)
    }

    fn create_sampler(
        &mut self,
        handle: u64,
        _desc: &KmtlSamplerDesc,
    ) -> Result<(), BackendError> {
        self.samplers.insert(handle);
        Ok(())
    }

    fn destroy_sampler(&mut self, handle: u64) {
        self.samplers.remove(&handle);
    }

    fn create_depth_stencil(
        &mut self,
        handle: u64,
        _desc: &KmtlDepthStencilDesc,
    ) -> Result<(), BackendError> {
        self.depth_stencils.insert(handle);
        Ok(())
    }

    fn destroy_depth_stencil(&mut self, handle: u64) {
        self.depth_stencils.remove(&handle);
    }

    fn create_render_pipeline(
        &mut self,
        handle: u64,
        desc: &KmtlRenderPipelineDesc,
    ) -> Result<(), BackendError> {
        let Some((_, vtype, _)) = self.functions.get(&desc.vertex_fn_handle) else {
            return Err(BackendError::new(
                KmtlStatus::ErrNoent,
                "unknown vertex function handle",
            ));
        };
        if *vtype != KMTL_FN_TYPE_VERTEX {
            return Err(BackendError::new(
                KmtlStatus::ErrInval,
                "vertexFunction is not a vertex shader",
            ));
        }
        if desc.fragment_fn_handle != 0 {
            let Some((_, ftype, _)) = self.functions.get(&desc.fragment_fn_handle) else {
                return Err(BackendError::new(
                    KmtlStatus::ErrNoent,
                    "unknown fragment function handle",
                ));
            };
            if *ftype != KMTL_FN_TYPE_FRAGMENT {
                return Err(BackendError::new(
                    KmtlStatus::ErrInval,
                    "fragmentFunction is not a fragment shader",
                ));
            }
        }
        self.render_pipelines.insert(handle);
        Ok(())
    }

    fn destroy_render_pipeline(&mut self, handle: u64) {
        self.render_pipelines.remove(&handle);
    }

    fn create_surface(
        &mut self,
        handle: u64,
        desc: &KmtlSurfaceDesc,
        tex_handles: &[u64],
    ) -> Result<KmtlSurfaceInfo, BackendError> {
        let w = if desc.width > 0 { desc.width } else { 1280 };
        let h = if desc.height > 0 { desc.height } else { 720 };
        let pf = if desc.pixel_format > 0 {
            desc.pixel_format
        } else {
            80
        };
        let dcount = clamp_surface_drawable_count(desc.drawable_count);
        let fb_only = (desc.flags & KMTL_SURFACE_FLAG_FRAMEBUFFER_ONLY) != 0;
        let td = KmtlTextureDesc {
            texture_type: 2,
            pixel_format: pf,
            width: w,
            height: h,
            depth: 1,
            mipmap_level_count: 1,
            sample_count: 1,
            array_length: 1,
            storage_mode: if fb_only { 2 } else { 0 },
            usage: 0x5,
            ..KmtlTextureDesc::default()
        };
        for &th in tex_handles {
            let _ = self.create_texture(th, &td)?;
        }
        let info = KmtlSurfaceInfo {
            width: w,
            height: h,
            window_width: w,
            window_height: h,
            scale_milli: 2000,
            pixel_format: pf,
            drawable_count: dcount,
            state_flags: 0,
        };
        self.surfaces.insert(handle, (info, tex_handles.to_vec()));
        Ok(info)
    }

    fn destroy_surface(&mut self, handle: u64) {
        if let Some((_, texs)) = self.surfaces.remove(&handle) {
            for th in texs {
                self.textures.remove(&th);
            }
        }
    }

    fn configure_surface(
        &mut self,
        handle: u64,
        desc: &KmtlSurfaceDesc,
        new_tex_handles: &[u64],
        old_tex_handles: &[u64],
    ) -> Result<KmtlSurfaceInfo, BackendError> {
        let (mut info, _) = self.surfaces.get(&handle).cloned().ok_or_else(|| {
            BackendError::new(KmtlStatus::ErrNoent, "unknown surface handle")
        })?;
        if !new_tex_handles.is_empty() {
            for &th in old_tex_handles {
                self.textures.remove(&th);
            }
            let w = if desc.width > 0 { desc.width } else { info.width };
            let h = if desc.height > 0 {
                desc.height
            } else {
                info.height
            };
            let pf = if desc.pixel_format > 0 {
                desc.pixel_format
            } else {
                info.pixel_format
            };
            let fb_only = (desc.flags & KMTL_SURFACE_FLAG_FRAMEBUFFER_ONLY) != 0;
            let td = KmtlTextureDesc {
                texture_type: 2,
                pixel_format: pf,
                width: w,
                height: h,
                depth: 1,
                mipmap_level_count: 1,
                sample_count: 1,
                array_length: 1,
                storage_mode: if fb_only { 2 } else { 0 },
                usage: 0x5,
                ..KmtlTextureDesc::default()
            };
            for &th in new_tex_handles {
                let _ = self.create_texture(th, &td)?;
            }
            info.width = w;
            info.height = h;
            info.pixel_format = pf;
            info.drawable_count = new_tex_handles.len() as u32;
            self.surfaces.insert(handle, (info, new_tex_handles.to_vec()));
        }
        Ok(info)
    }

    fn present_drawable(
        &mut self,
        surface_handle: u64,
        tex_handle: u64,
        drawable_id: u64,
        flags: u32,
        _target_time_ns: u64,
        _min_duration_ns: u64,
    ) -> Result<(u64, u32), BackendError> {
        if !self.surfaces.contains_key(&surface_handle) {
            return Err(BackendError::new(
                KmtlStatus::ErrNoent,
                "unknown surface handle",
            ));
        }
        self.clock_ns = self.clock_ns.saturating_add(16_666_667);
        self.presented_drawables
            .push((surface_handle, tex_handle, drawable_id, flags));
        Ok((self.clock_ns, 0))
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
        self.textures.clear();
        self.samplers.clear();
        self.depth_stencils.clear();
        self.render_pipelines.clear();
        self.surfaces.clear();
        self.presented_drawables.clear();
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
            flags: KMTL_FEAT_UNIFIED_MEMORY | KMTL_FEAT_NATIVE_METALLIB,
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
