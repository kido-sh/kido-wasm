use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Instant;

use air2_core::{TargetCaps, TargetProfile};
use air2_naga::{
    compile_metallib_kernel_to_wgsl, list_metallib_compute_kernels, CompileOptions, CompiledWgsl,
    FunctionConstantValue,
};
use kido_devices::pci::SharedMemoryRegion;
use kido_virtio_metal::{
    BackendError, CommitTiming, CompileSourceRequest, DeviceCaps, FunctionConstant, FunctionInfo,
    KmtlCmd, KmtlStatus, MetalBackend, PipelineInfo,
};

const MAX_PSO_CACHE_ENTRIES: usize = 64;
const MAX_DYNAMIC_TG_BYTES: u32 = 32 * 1024;

type PsoCacheKey = ([u32; 3], u32);

fn resolve_dynamic_tg_bytes(tg_mem: &BTreeMap<u32, u32>) -> u32 {
    let raw = tg_mem.values().copied().max().unwrap_or(0);
    if raw == 0 {
        0
    } else {
        raw.next_multiple_of(4)
    }
}

struct WgpuMetalBuffer {
    shm_offset: u64,
    size: u64,
    gpu_buf: wgpu::Buffer,
}

struct WgpuMetalFn {
    lib_bytes: Arc<Vec<u8>>,
    name: String,
    constants: BTreeMap<u32, FunctionConstantValue>,
    binding_mask: u32,
    readonly_mask: u32,
}

struct WgpuCompiledPso {
    pipeline: wgpu::ComputePipeline,
    compiled: CompiledWgsl,
}

struct WgpuMetalPso {
    lib_bytes: Arc<Vec<u8>>,
    name: String,
    constants: BTreeMap<u32, FunctionConstantValue>,
    cache: BTreeMap<PsoCacheKey, WgpuCompiledPso>,
}

/// Native `wgpu` GPU backend for `kido-wasm-run --gpu` using `air2-naga`.
pub struct WgpuMetalBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    caps: DeviceCaps,
    epoch: Instant,
    buffers: BTreeMap<u64, WgpuMetalBuffer>,
    libraries: BTreeMap<u64, Arc<Vec<u8>>>,
    functions: BTreeMap<u64, WgpuMetalFn>,
    pipelines: BTreeMap<u64, WgpuMetalPso>,
    last_timing: CommitTiming,
}

impl WgpuMetalBackend {
    pub fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| format!("failed to obtain WebGPU adapter: {e}"))?;

        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("kido-wasm-cli-wgpu"),
            ..Default::default()
        }))
        .map_err(|e| format!("failed to create WebGPU device: {e}"))?;

        let limits = device.limits();
        let mut caps = DeviceCaps::default();
        if !info.name.is_empty() {
            caps.name = format!("{} (wgpu)", info.name);
        }
        let max_inv = limits.max_compute_invocations_per_workgroup.clamp(1, 1024);
        caps.max_threads_per_threadgroup = [
            limits.max_compute_workgroup_size_x.clamp(1, max_inv),
            limits.max_compute_workgroup_size_y.clamp(1, max_inv),
            limits.max_compute_workgroup_size_z.clamp(1, 64),
        ];
        let base_webgpu_caps = TargetCaps::from_profile(TargetProfile::WebGpu);
        let min_tg_mem = base_webgpu_caps.max_workgroup_memory.max(16384);
        caps.max_threadgroup_memory_length = limits
            .max_compute_workgroup_storage_size
            .clamp(min_tg_mem, MAX_DYNAMIC_TG_BYTES);
        caps.min_buffer_offset_alignment =
            (limits.min_storage_buffer_offset_alignment as u64).max(4);
        caps.max_workgroups_per_dimension = limits.max_compute_workgroups_per_dimension.max(1);
        caps.max_buffer_length = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        caps.recommended_max_working_set_size = caps.max_buffer_length;

        Ok(Self {
            device,
            queue,
            caps,
            epoch: Instant::now(),
            buffers: BTreeMap::new(),
            libraries: BTreeMap::new(),
            functions: BTreeMap::new(),
            pipelines: BTreeMap::new(),
            last_timing: CommitTiming::default(),
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.caps.name
    }

    fn convert_fc(fc: &FunctionConstant) -> Result<FunctionConstantValue, BackendError> {
        match fc.data_type {
            53 if fc.value.len() == 1 => Ok(FunctionConstantValue::Bool(fc.value[0] != 0)),
            3 if fc.value.len() == 4 => Ok(FunctionConstantValue::F32(f32::from_le_bytes([
                fc.value[0],
                fc.value[1],
                fc.value[2],
                fc.value[3],
            ]))),
            29 if fc.value.len() == 4 => Ok(FunctionConstantValue::I32(i32::from_le_bytes([
                fc.value[0],
                fc.value[1],
                fc.value[2],
                fc.value[3],
            ]))),
            33 if fc.value.len() == 4 => Ok(FunctionConstantValue::U32(u32::from_le_bytes([
                fc.value[0],
                fc.value[1],
                fc.value[2],
                fc.value[3],
            ]))),
            37 if fc.value.len() == 2 => Ok(FunctionConstantValue::I32(
                i16::from_le_bytes([fc.value[0], fc.value[1]]) as i32,
            )),
            41 if fc.value.len() == 2 => Ok(FunctionConstantValue::U32(
                u16::from_le_bytes([fc.value[0], fc.value[1]]) as u32,
            )),
            45 if fc.value.len() == 1 => Ok(FunctionConstantValue::I32((fc.value[0] as i8) as i32)),
            49 if fc.value.len() == 1 => Ok(FunctionConstantValue::U32(fc.value[0] as u32)),
            _ => Err(BackendError::new(
                KmtlStatus::ErrUnsupp,
                format!(
                    "unsupported function constant data_type={} len={}",
                    fc.data_type,
                    fc.value.len()
                ),
            )),
        }
    }

    fn ensure_pso(
        &mut self,
        pso_handle: u64,
        wg_size: [u32; 3],
        dynamic_threadgroup_bytes: u32,
    ) -> Result<(), BackendError> {
        let cache_key: PsoCacheKey = (wg_size, dynamic_threadgroup_bytes);
        let already = self
            .pipelines
            .get(&pso_handle)
            .ok_or_else(|| BackendError::new(KmtlStatus::ErrNoent, "unknown pipeline"))?
            .cache
            .contains_key(&cache_key);
        if already {
            return Ok(());
        }
        let (lib, name, constants) = {
            let pso = self.pipelines.get(&pso_handle).unwrap();
            (
                Arc::clone(&pso.lib_bytes),
                pso.name.clone(),
                pso.constants.clone(),
            )
        };
        let opts = CompileOptions {
            workgroup_size: wg_size,
            function_constants: constants,
            dynamic_threadgroup_bytes,
            ..Default::default()
        };
        let compiled = compile_metallib_kernel_to_wgsl(&lib, &name, &opts)
            .map_err(|e| BackendError::new(KmtlStatus::ErrCompile, e.to_string()))?;

        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&compiled.entry_point),
                source: wgpu::ShaderSource::Wgsl(compiled.wgsl.as_str().into()),
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&compiled.entry_point),
                layout: None,
                module: &shader,
                entry_point: Some(&compiled.entry_point),
                compilation_options: Default::default(),
                cache: None,
            });
        let pso = self.pipelines.get_mut(&pso_handle).unwrap();
        if pso.cache.len() >= MAX_PSO_CACHE_ENTRIES {
            if let Some(&oldest) = pso.cache.keys().next() {
                pso.cache.remove(&oldest);
            }
        }
        pso.cache
            .insert(cache_key, WgpuCompiledPso { pipeline, compiled });
        Ok(())
    }

    fn flush_gpu_batch(
        &self,
        encoder_opt: &mut Option<wgpu::CommandEncoder>,
        uploaded_in_batch: &mut BTreeSet<u64>,
        writable_touched: &mut BTreeSet<u64>,
        shm: &SharedMemoryRegion,
    ) -> Result<(), BackendError> {
        let Some(mut encoder) = encoder_opt.take() else {
            return Ok(());
        };
        let mut staging = Vec::new();
        for &h in writable_touched.iter() {
            if let Some(brec) = self.buffers.get(&h) {
                let sb = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("kmtl-readback"),
                    size: brec.size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                encoder.copy_buffer_to_buffer(&brec.gpu_buf, 0, &sb, 0, brec.size);
                staging.push((brec.shm_offset, sb));
            }
        }
        self.queue.submit(Some(encoder.finish()));
        uploaded_in_batch.clear();
        writable_touched.clear();

        for (shm_off, sb) in staging {
            let slice = sb.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| BackendError::new(KmtlStatus::ErrGpu, e.to_string()))?;
            rx.recv()
                .map_err(|_| BackendError::new(KmtlStatus::ErrGpu, "readback channel closed"))?
                .map_err(|e| BackendError::new(KmtlStatus::ErrGpu, e.to_string()))?;
            let view = slice
                .get_mapped_range()
                .map_err(|e| BackendError::new(KmtlStatus::ErrGpu, e.to_string()))?;
            shm.write_bytes(shm_off, &view)
                .map_err(|_| BackendError::new(KmtlStatus::ErrIo, "shm write OOB"))?;
            drop(view);
            sb.unmap();
        }
        Ok(())
    }
}

impl MetalBackend for WgpuMetalBackend {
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
        let size = aligned_len.max(4).next_multiple_of(4);
        let gpu_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kmtl-wgpu-buf"),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.buffers.insert(
            handle,
            WgpuMetalBuffer {
                shm_offset,
                size,
                gpu_buf,
            },
        );
        Ok(())
    }

    fn destroy_buffer(&mut self, handle: u64) {
        self.buffers.remove(&handle);
    }

    fn create_library_source(
        &mut self,
        _handle: u64,
        _req: &CompileSourceRequest,
    ) -> Result<Vec<String>, BackendError> {
        Err(BackendError::new(
            KmtlStatus::ErrUnsupp,
            "runtime MSL source compilation not supported; use .metallib",
        ))
    }

    fn create_library_data(
        &mut self,
        handle: u64,
        data: &[u8],
    ) -> Result<Vec<String>, BackendError> {
        let names = list_metallib_compute_kernels(data)
            .map_err(|e| BackendError::new(KmtlStatus::ErrCompile, e.to_string()))?;
        self.libraries.insert(handle, Arc::new(data.to_vec()));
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
        let lib = self
            .libraries
            .get(&lib_handle)
            .ok_or_else(|| BackendError::new(KmtlStatus::ErrNoent, "unknown library"))?;
        let mut fc_map = BTreeMap::new();
        for fc in constants {
            let v = Self::convert_fc(fc)?;
            fc_map.insert(fc.index, v);
        }
        let probe = compile_metallib_kernel_to_wgsl(
            lib,
            name,
            &CompileOptions {
                function_constants: fc_map.clone(),
                dynamic_threadgroup_bytes: 0,
                ..Default::default()
            },
        )
        .map_err(|e| BackendError::new(KmtlStatus::ErrCompile, e.to_string()))?;
        let binding_mask = probe.binding_mask();
        let readonly_mask = probe.readonly_mask();
        self.functions.insert(
            handle,
            WgpuMetalFn {
                lib_bytes: Arc::clone(lib),
                name: name.to_string(),
                constants: fc_map,
                binding_mask,
                readonly_mask,
            },
        );
        Ok(FunctionInfo {
            binding_mask,
            readonly_mask,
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
        let f = self
            .functions
            .get(&fn_handle)
            .ok_or_else(|| BackendError::new(KmtlStatus::ErrNoent, "unknown function"))?;
        let max_tg = if max_total_threads == 0 {
            self.caps.max_threads_per_threadgroup[0]
        } else {
            max_total_threads.min(self.caps.max_threads_per_threadgroup[0])
        };
        let info = PipelineInfo {
            max_total_threads_per_threadgroup: max_tg,
            thread_execution_width: self.caps.subgroup_size,
            binding_mask: f.binding_mask,
            readonly_mask: f.readonly_mask,
        };
        self.pipelines.insert(
            handle,
            WgpuMetalPso {
                lib_bytes: Arc::clone(&f.lib_bytes),
                name: f.name.clone(),
                constants: f.constants.clone(),
                cache: BTreeMap::new(),
            },
        );
        Ok(info)
    }

    fn destroy_pipeline(&mut self, handle: u64) {
        self.pipelines.remove(&handle);
    }

    fn commit(
        &mut self,
        _queue_handle: u64,
        commands: &[KmtlCmd],
        shm: &SharedMemoryRegion,
        _wait_completed: bool,
    ) -> Result<CommitTiming, BackendError> {
        enum SlotBinding {
            Buf { handle: u64, offset: u64 },
            Bytes(Vec<u8>),
        }

        let start_ns = self.epoch.elapsed().as_nanos() as u64;
        let mut cur_pso: Option<u64> = None;
        let mut slots: BTreeMap<u32, SlotBinding> = BTreeMap::new();
        let mut tg_mem: BTreeMap<u32, u32> = BTreeMap::new();
        let mut encoder: Option<wgpu::CommandEncoder> = None;
        let mut uploaded_in_batch: BTreeSet<u64> = BTreeSet::new();
        let mut writable_touched: BTreeSet<u64> = BTreeSet::new();
        let mut temp_bufs: Vec<wgpu::Buffer> = Vec::new();

        for cmd in commands {
            match cmd {
                KmtlCmd::BeginCompute => {
                    slots.clear();
                    tg_mem.clear();
                    cur_pso = None;
                }
                KmtlCmd::BeginBlit => {
                    self.flush_gpu_batch(
                        &mut encoder,
                        &mut uploaded_in_batch,
                        &mut writable_touched,
                        shm,
                    )?;
                    slots.clear();
                    tg_mem.clear();
                    cur_pso = None;
                }
                KmtlCmd::EndEncoder => {
                    slots.clear();
                    tg_mem.clear();
                    cur_pso = None;
                }
                KmtlCmd::SetPipeline { pso_handle } => {
                    cur_pso = Some(*pso_handle);
                }
                KmtlCmd::SetBuffer {
                    index,
                    buf_handle,
                    offset,
                } => {
                    if *buf_handle == 0 {
                        slots.remove(index);
                    } else {
                        slots.insert(
                            *index,
                            SlotBinding::Buf {
                                handle: *buf_handle,
                                offset: *offset,
                            },
                        );
                    }
                }
                KmtlCmd::SetBufferOffset { index, offset } => {
                    if let Some(SlotBinding::Buf { offset: o, .. }) = slots.get_mut(index) {
                        *o = *offset;
                    }
                }
                KmtlCmd::SetBytes { index, bytes } => {
                    slots.insert(*index, SlotBinding::Bytes(bytes.clone()));
                }
                KmtlCmd::SetTgMem { index, length } => {
                    if *length > self.caps.max_threadgroup_memory_length {
                        return Err(BackendError::new(
                            KmtlStatus::ErrInval,
                            "threadgroup memory exceeds device limit",
                        ));
                    }
                    if *length == 0 {
                        tg_mem.remove(index);
                    } else {
                        tg_mem.insert(*index, *length);
                    }
                }
                KmtlCmd::DispatchThreadgroups { grid, threads }
                | KmtlCmd::DispatchThreads { grid, threads } => {
                    let pso_h = cur_pso.ok_or_else(|| {
                        BackendError::new(KmtlStatus::ErrInval, "dispatch without pipeline")
                    })?;
                    let wg = [
                        (threads[0] as u32).max(1),
                        (threads[1] as u32).max(1),
                        (threads[2] as u32).max(1),
                    ];
                    let groups = if matches!(cmd, KmtlCmd::DispatchThreadgroups { .. }) {
                        [grid[0] as u32, grid[1] as u32, grid[2] as u32]
                    } else {
                        [
                            (grid[0] as u32).div_ceil(wg[0]),
                            (grid[1] as u32).div_ceil(wg[1]),
                            (grid[2] as u32).div_ceil(wg[2]),
                        ]
                    };
                    let dyn_tg_bytes = resolve_dynamic_tg_bytes(&tg_mem);
                    let cache_key: PsoCacheKey = (wg, dyn_tg_bytes);
                    self.ensure_pso(pso_h, wg, dyn_tg_bytes)?;

                    let bindings_meta = self.pipelines[&pso_h].cache[&cache_key]
                        .compiled
                        .bindings
                        .clone();
                    let mut bound_refs: Vec<(u32, Option<u64>, u64, usize)> = Vec::new();
                    for binfo in &bindings_meta {
                        let slot = slots.get(&binfo.binding).ok_or_else(|| {
                            BackendError::new(KmtlStatus::ErrInval, "missing buffer binding")
                        })?;
                        match slot {
                            SlotBinding::Buf { handle, offset } => {
                                let brec = self.buffers.get(handle).ok_or_else(|| {
                                    BackendError::new(KmtlStatus::ErrNoent, "unknown buffer")
                                })?;
                                if uploaded_in_batch.insert(*handle) {
                                    let mut raw = vec![0u8; brec.size as usize];
                                    shm.read_bytes(brec.shm_offset, &mut raw).map_err(|_| {
                                        BackendError::new(KmtlStatus::ErrIo, "shm read OOB")
                                    })?;
                                    self.queue.write_buffer(&brec.gpu_buf, 0, &raw);
                                }
                                if !binfo.read_only {
                                    writable_touched.insert(*handle);
                                }
                                bound_refs.push((binfo.binding, Some(*handle), *offset, 0));
                            }
                            SlotBinding::Bytes(data) => {
                                let aligned = data.len().max(4).next_multiple_of(4);
                                let mut padded = data.clone();
                                padded.resize(aligned, 0);
                                let tmp = self.device.create_buffer(&wgpu::BufferDescriptor {
                                    label: Some("kmtl-setbytes"),
                                    size: aligned as u64,
                                    usage: wgpu::BufferUsages::STORAGE
                                        | wgpu::BufferUsages::COPY_DST,
                                    mapped_at_creation: false,
                                });
                                self.queue.write_buffer(&tmp, 0, &padded);
                                let tidx = temp_bufs.len();
                                temp_bufs.push(tmp);
                                bound_refs.push((binfo.binding, None, 0, tidx));
                            }
                        }
                    }

                    let enc = encoder.get_or_insert_with(|| {
                        self.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("kmtl-commit"),
                            })
                    });
                    let pso = &self.pipelines[&pso_h].cache[&cache_key].pipeline;
                    let entries: Vec<wgpu::BindGroupEntry<'_>> = bound_refs
                        .iter()
                        .map(|&(binding, buf_h, off, tidx)| {
                            if let Some(h) = buf_h {
                                let brec = &self.buffers[&h];
                                wgpu::BindGroupEntry {
                                    binding,
                                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                        buffer: &brec.gpu_buf,
                                        offset: off,
                                        size: None,
                                    }),
                                }
                            } else {
                                wgpu::BindGroupEntry {
                                    binding,
                                    resource: temp_bufs[tidx].as_entire_binding(),
                                }
                            }
                        })
                        .collect();
                    let bgl = pso.get_bind_group_layout(0);
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("kmtl-bg"),
                        layout: &bgl,
                        entries: &entries,
                    });
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("kmtl-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(pso);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
                }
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
                    let len = usize::try_from(*size)
                        .map_err(|_| BackendError::new(KmtlStatus::ErrInval, "fill size overflow"))?;
                    let d_off = dst.shm_offset.checked_add(*offset).ok_or_else(|| {
                        BackendError::new(KmtlStatus::ErrInval, "blit fill shm overflow")
                    })?;
                    shm.fill_bytes(d_off, len, *value)
                        .map_err(|e| BackendError::new(KmtlStatus::ErrIo, e))?;
                }
                KmtlCmd::DispatchIndirect { .. } => {
                    return Err(BackendError::new(
                        KmtlStatus::ErrUnsupp,
                        "indirect dispatch is not yet supported on WebGPU backend",
                    ));
                }
                KmtlCmd::MemoryBarrier { .. } => {}
            }
        }

        self.flush_gpu_batch(
            &mut encoder,
            &mut uploaded_in_batch,
            &mut writable_touched,
            shm,
        )?;
        let end_ns = self.epoch.elapsed().as_nanos() as u64;
        let timing = CommitTiming {
            gpu_start_ns: start_ns,
            gpu_end_ns: end_ns.max(start_ns + 1),
        };
        self.last_timing = timing;
        Ok(timing)
    }

    fn wait_queue(
        &mut self,
        _queue_handle: u64,
        _target_seq: u64,
        _shm: &SharedMemoryRegion,
    ) -> Result<CommitTiming, BackendError> {
        Ok(self.last_timing)
    }

    fn reset(&mut self) {
        self.buffers.clear();
        self.libraries.clear();
        self.functions.clear();
        self.pipelines.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_dynamic_tg_bytes_handles_empty_single_multi_and_alignment() {
        let mut tg_mem = BTreeMap::new();
        assert_eq!(resolve_dynamic_tg_bytes(&tg_mem), 0);

        tg_mem.insert(0, 128);
        assert_eq!(resolve_dynamic_tg_bytes(&tg_mem), 128);

        tg_mem.insert(1, 512);
        assert_eq!(resolve_dynamic_tg_bytes(&tg_mem), 512);

        tg_mem.remove(&1);
        assert_eq!(resolve_dynamic_tg_bytes(&tg_mem), 128);

        tg_mem.insert(0, 130);
        assert_eq!(resolve_dynamic_tg_bytes(&tg_mem), 132);
    }
}
