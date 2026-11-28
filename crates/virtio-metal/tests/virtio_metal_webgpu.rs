//! Full-stack end-to-end integration test:
//! Guest VirtIO-PCI VQ0 + 64-bit SHM BAR4 -> `kido-virtio-metal` (`kmtl_proto`)
//! -> `kido-metal-wgsl` (`air2naga`: real Apple `.metallib` -> `naga::Module` -> WGSL)
//! -> real WebGPU GPU execution (`wgpu`) -> verified results read back from guest SHM BAR4!

#![cfg(not(target_arch = "wasm32"))]

use std::collections::{BTreeMap, BTreeSet};

use kido_arm64_core::SystemBus;
use kido_devices::boot::{PCIE_ECAM_HIGH_BASE, PCIE_MMIO64_BASE};
use kido_devices::memory::RAM_BASE;
use kido_devices::pci::{
    SharedMemoryRegion, ShmBarConfig, VIRTIO_COMMON_OFF, VIRTIO_NOTIFY_OFF,
};
use kido_devices::virtio::{
    VIRTIO_STATUS_ACKNOWLEDGE, VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK,
    VIRTIO_STATUS_FEATURES_OK,
};
use kido_devices::Machine;
use kido_metal_wgsl::{
    compile_metallib_kernel_to_wgsl, list_metallib_compute_kernels, CompileOptions, CompiledWgsl,
    FunctionConstantValue,
};
use kido_virtio_metal::proto::align_up_usize;
use kido_virtio_metal::{
    BackendError, CommitTiming, CompileSourceRequest, DeviceCaps, FunctionConstant, FunctionInfo,
    KmtlCmd, KmtlFuncConst, KmtlFunctionReq, KmtlOpcode, KmtlReqHdr, KmtlRespHdr, KmtlStatus,
    MetalBackend, PipelineInfo, VirtioMetal, KMTL_COMMIT_WAIT_COMPLETED, KMTL_RESP_HDR_LEN,
};

const REAL_METALLIB: &[u8] = include_bytes!("../../metal-wgsl/tests/fixtures/real_apple_kernels.metallib");

struct WgpuMetalBuffer {
    shm_offset: u64,
    aligned_len: u64,
    gpu_buf: wgpu::Buffer,
}

struct WgpuMetalFn {
    lib_handle: u64,
    name: String,
    constants: BTreeMap<u32, FunctionConstantValue>,
}

struct WgpuCompiledPso {
    pipeline: wgpu::ComputePipeline,
    compiled: CompiledWgsl,
}

struct WgpuMetalBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    buffers: BTreeMap<u64, WgpuMetalBuffer>,
    libraries: BTreeMap<u64, Vec<u8>>,
    functions: BTreeMap<u64, WgpuMetalFn>,
    pipelines: BTreeMap<u64, (u64, BTreeMap<[u32; 3], WgpuCompiledPso>)>,
    clock_ns: u64,
}

impl WgpuMetalBackend {
    fn new() -> Self {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .or_else(|_| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
                ..Default::default()
            }))
        })
        .expect("failed to obtain WebGPU adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("kido-virtio-metal-wgpu"),
            ..Default::default()
        }))
        .expect("failed to create WebGPU device");
        Self {
            device,
            queue,
            buffers: BTreeMap::new(),
            libraries: BTreeMap::new(),
            functions: BTreeMap::new(),
            pipelines: BTreeMap::new(),
            clock_ns: 1_000,
        }
    }

    fn convert_fc(fc: &FunctionConstant) -> Option<FunctionConstantValue> {
        match fc.data_type {
            // MTLDataTypeBool = 53
            53 => Some(FunctionConstantValue::Bool(
                fc.value.first().copied().unwrap_or(0) != 0,
            )),
            // MTLDataTypeFloat = 3
            3 if fc.value.len() >= 4 => Some(FunctionConstantValue::F32(f32::from_le_bytes([
                fc.value[0],
                fc.value[1],
                fc.value[2],
                fc.value[3],
            ]))),
            // MTLDataTypeInt = 29
            29 if fc.value.len() >= 4 => Some(FunctionConstantValue::I32(i32::from_le_bytes([
                fc.value[0],
                fc.value[1],
                fc.value[2],
                fc.value[3],
            ]))),
            // MTLDataTypeUInt = 33
            33 if fc.value.len() >= 4 => Some(FunctionConstantValue::U32(u32::from_le_bytes([
                fc.value[0],
                fc.value[1],
                fc.value[2],
                fc.value[3],
            ]))),
            _ if fc.value.len() >= 4 => Some(FunctionConstantValue::U32(u32::from_le_bytes([
                fc.value[0],
                fc.value[1],
                fc.value[2],
                fc.value[3],
            ]))),
            _ => None,
        }
    }

    fn ensure_pso(&mut self, pso_handle: u64, wg_size: [u32; 3]) -> Result<(), BackendError> {
        let (fn_handle, already) = {
            let entry = self
                .pipelines
                .get(&pso_handle)
                .ok_or_else(|| BackendError::new(KmtlStatus::ErrNoent, "unknown pipeline"))?;
            (entry.0, entry.1.contains_key(&wg_size))
        };
        if already {
            return Ok(());
        }
        let f = self
            .functions
            .get(&fn_handle)
            .ok_or_else(|| BackendError::new(KmtlStatus::ErrNoent, "unknown function"))?;
        let lib = self
            .libraries
            .get(&f.lib_handle)
            .ok_or_else(|| BackendError::new(KmtlStatus::ErrNoent, "unknown library"))?;
        let opts = CompileOptions {
            workgroup_size: wg_size,
            function_constants: f.constants.clone(),
            ..Default::default()
        };
        let compiled = compile_metallib_kernel_to_wgsl(lib, &f.name, &opts)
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
        self.pipelines
            .get_mut(&pso_handle)
            .unwrap()
            .1
            .insert(wg_size, WgpuCompiledPso { pipeline, compiled });
        Ok(())
    }
}

impl MetalBackend for WgpuMetalBackend {
    fn caps(&self) -> DeviceCaps {
        DeviceCaps::default()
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
                aligned_len: size,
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
        self.libraries.insert(handle, data.to_vec());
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
            if let Some(v) = Self::convert_fc(fc) {
                fc_map.insert(fc.index, v);
            }
        }
        // Probe compilation with default workgroup size to extract exact binding masks!
        let probe = compile_metallib_kernel_to_wgsl(
            lib,
            name,
            &CompileOptions {
                function_constants: fc_map.clone(),
                ..Default::default()
            },
        )
        .map_err(|e| BackendError::new(KmtlStatus::ErrCompile, e.to_string()))?;
        let mut binding_mask = 0u32;
        let mut readonly_mask = 0u32;
        for b in &probe.bindings {
            if b.binding < 32 {
                binding_mask |= 1u32 << b.binding;
                if b.read_only {
                    readonly_mask |= 1u32 << b.binding;
                }
            }
        }
        self.functions.insert(
            handle,
            WgpuMetalFn {
                lib_handle,
                name: name.to_string(),
                constants: fc_map,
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
        _max_total_threads: u32,
    ) -> Result<PipelineInfo, BackendError> {
        if !self.functions.contains_key(&fn_handle) {
            return Err(BackendError::new(KmtlStatus::ErrNoent, "unknown function"));
        }
        self.pipelines.insert(handle, (fn_handle, BTreeMap::new()));
        Ok(PipelineInfo {
            max_total_threads_per_threadgroup: 256,
            thread_execution_width: 32,
            binding_mask: 0,
            readonly_mask: 0,
        })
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

        let mut cur_pso: Option<u64> = None;
        let mut slots: BTreeMap<u32, SlotBinding> = BTreeMap::new();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kmtl-commit"),
            });
        let mut writable_touched: BTreeSet<u64> = BTreeSet::new();
        let mut temp_bufs: Vec<wgpu::Buffer> = Vec::new();
        let mut dispatches_recorded = false;

        for cmd in commands {
            match cmd {
                KmtlCmd::BeginCompute => {
                    slots.clear();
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
                    slots.insert(
                        *index,
                        SlotBinding::Buf {
                            handle: *buf_handle,
                            offset: *offset,
                        },
                    );
                }
                KmtlCmd::SetBufferOffset { index, offset } => {
                    if let Some(SlotBinding::Buf { offset: o, .. }) = slots.get_mut(index) {
                        *o = *offset;
                    }
                }
                KmtlCmd::SetBytes { index, bytes } => {
                    slots.insert(*index, SlotBinding::Bytes(bytes.clone()));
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
                    self.ensure_pso(pso_h, wg)?;

                    let bindings_meta = self.pipelines[&pso_h].1[&wg].compiled.bindings.clone();
                    // Create temporary buffers for SetBytes and upload latest guest SHM data.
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
                                let mut raw = vec![0u8; brec.aligned_len as usize];
                                shm.read_bytes(brec.shm_offset, &mut raw)
                                    .map_err(|_| {
                                        BackendError::new(KmtlStatus::ErrIo, "shm read OOB")
                                    })?;
                                self.queue.write_buffer(&brec.gpu_buf, 0, &raw);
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
                                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                                    mapped_at_creation: false,
                                });
                                self.queue.write_buffer(&tmp, 0, &padded);
                                let tidx = temp_bufs.len();
                                temp_bufs.push(tmp);
                                bound_refs.push((binfo.binding, None, 0, tidx));
                            }
                        }
                    }

                    let pso = &self.pipelines[&pso_h].1[&wg].pipeline;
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
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("kmtl-pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(pso);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
                    dispatches_recorded = true;
                }
                _ => {}
            }
        }

        if dispatches_recorded {
            let mut staging = Vec::new();
            for &h in &writable_touched {
                let brec = &self.buffers[&h];
                let sb = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("kmtl-readback"),
                    size: brec.aligned_len,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                encoder.copy_buffer_to_buffer(&brec.gpu_buf, 0, &sb, 0, brec.aligned_len);
                staging.push((brec.shm_offset, sb));
            }
            self.queue.submit(Some(encoder.finish()));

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
                    .unwrap()
                    .map_err(|e| BackendError::new(KmtlStatus::ErrGpu, e.to_string()))?;
                let view = slice
                    .get_mapped_range()
                    .map_err(|e| BackendError::new(KmtlStatus::ErrGpu, e.to_string()))?;
                shm.write_bytes(shm_off, &view)
                    .map_err(|_| BackendError::new(KmtlStatus::ErrIo, "shm write OOB"))?;
                drop(view);
                sb.unmap();
            }
        }

        let start = self.clock_ns;
        self.clock_ns += 500;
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
            gpu_start_ns: self.clock_ns,
            gpu_end_ns: self.clock_ns,
        })
    }

    fn reset(&mut self) {
        self.buffers.clear();
        self.libraries.clear();
        self.functions.clear();
        self.pipelines.clear();
    }
}

#[test]
fn virtio_pci_metal_end_to_end_real_metallib_on_webgpu() {
    let mut vm = Machine::new(16 * 1024 * 1024, 1_750_000_000).unwrap();
    let shm = SharedMemoryRegion::new(4 * 1024 * 1024).unwrap();
    let shm_cfg = ShmBarConfig::from_region(&shm).unwrap();
    let backend = WgpuMetalBackend::new();
    let vdev = VirtioMetal::new(shm, Box::new(backend));

    let slot = vm
        .attach_virtio_device_with_shm(Box::new(vdev), Some(shm_cfg))
        .unwrap();
    let ecam = PCIE_ECAM_HIGH_BASE + ((slot as u64) << 15);
    let bar0_base: u64 = 0x1000_0000;
    let bar4_base: u64 = PCIE_MMIO64_BASE;

    // Configure BAR0 (modern VirtIO caps) and 64-bit BAR4/BAR5 (SHM aperture).
    vm.bus.mmio_write(ecam + 0x10, 4, bar0_base);
    vm.bus.mmio_write(ecam + 0x20, 4, bar4_base as u32 as u64);
    vm.bus.mmio_write(ecam + 0x24, 4, (bar4_base >> 32) as u32 as u64);
    vm.bus.mmio_write(ecam + 0x04, 2, 0x0006);

    // VirtIO modern handshake + VQ0 setup.
    let common = bar0_base + VIRTIO_COMMON_OFF as u64;
    vm.bus.mmio_write(common + 0x14, 1, 0);
    vm.bus.mmio_write(
        common + 0x14,
        1,
        (VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER) as u64,
    );
    vm.bus.mmio_write(common + 0x08, 4, 1);
    vm.bus.mmio_write(common + 0x0c, 4, 1);
    vm.bus.mmio_write(
        common + 0x14,
        1,
        (VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK) as u64,
    );

    let desc_gpa = RAM_BASE + 0x1000;
    let avail_gpa = RAM_BASE + 0x2000;
    let used_gpa = RAM_BASE + 0x3000;
    let req_gpa = RAM_BASE + 0x10_0000;
    let resp_gpa = RAM_BASE + 0x30_0000;

    vm.bus.mmio_write(common + 0x16, 2, 0);
    vm.bus.mmio_write(common + 0x20, 8, desc_gpa);
    vm.bus.mmio_write(common + 0x28, 8, avail_gpa);
    vm.bus.mmio_write(common + 0x30, 8, used_gpa);
    vm.bus.mmio_write(common + 0x18, 2, 16);
    vm.bus.mmio_write(common + 0x1c, 2, 1);
    vm.bus.mmio_write(
        common + 0x14,
        1,
        (VIRTIO_STATUS_ACKNOWLEDGE
            | VIRTIO_STATUS_DRIVER
            | VIRTIO_STATUS_FEATURES_OK
            | VIRTIO_STATUS_DRIVER_OK) as u64,
    );

    let mut avail_idx = 0u16;
    let mut rpc = |vm: &mut Machine,
                   req: &KmtlReqHdr,
                   in_payload: &[u8],
                   out_cap: usize|
     -> (KmtlRespHdr, Vec<u8>) {
        let mut req_bytes = Vec::with_capacity(40 + in_payload.len());
        req_bytes.extend_from_slice(&req.encode());
        req_bytes.extend_from_slice(in_payload);
        vm.bus.ram.write_slice(req_gpa, &req_bytes).unwrap();
        let total_out = KMTL_RESP_HDR_LEN + out_cap;
        vm.bus.ram.zero_range(resp_gpa, total_out).unwrap();

        let d0 = desc_gpa;
        vm.bus.ram.write_slice(d0, &req_gpa.to_le_bytes()).unwrap();
        vm.bus
            .ram
            .write_slice(d0 + 8, &(req_bytes.len() as u32).to_le_bytes())
            .unwrap();
        vm.bus.ram.write_slice(d0 + 12, &1u16.to_le_bytes()).unwrap();
        vm.bus.ram.write_slice(d0 + 14, &1u16.to_le_bytes()).unwrap();

        let d1 = desc_gpa + 16;
        vm.bus.ram.write_slice(d1, &resp_gpa.to_le_bytes()).unwrap();
        vm.bus
            .ram
            .write_slice(d1 + 8, &(total_out as u32).to_le_bytes())
            .unwrap();
        vm.bus.ram.write_slice(d1 + 12, &2u16.to_le_bytes()).unwrap();
        vm.bus.ram.write_slice(d1 + 14, &0u16.to_le_bytes()).unwrap();

        let slot = (avail_idx as u64) % 16;
        vm.bus
            .ram
            .write_slice(avail_gpa + 4 + slot * 2, &0u16.to_le_bytes())
            .unwrap();
        avail_idx = avail_idx.wrapping_add(1);
        vm.bus
            .ram
            .write_slice(avail_gpa + 2, &avail_idx.to_le_bytes())
            .unwrap();
        vm.bus
            .mmio_write(bar0_base + VIRTIO_NOTIFY_OFF as u64, 2, 0);

        let mut out = vec![0u8; total_out];
        vm.bus.ram.read_slice(resp_gpa, &mut out).unwrap();
        let hdr = KmtlRespHdr::decode(&out[..KMTL_RESP_HDR_LEN]).unwrap();
        let extra = out[KMTL_RESP_HDR_LEN..KMTL_RESP_HDR_LEN + hdr.extra_len as usize].to_vec();
        (hdr, extra)
    };

    // 1. ClientOpen (client_id = 1)
    let client: u32 = 1;
    let (resp, _) = rpc(
        &mut vm,
        &KmtlReqHdr::new(KmtlOpcode::ClientOpen, client, 0, 0, 0),
        &[],
        0,
    );
    assert_eq!(resp.status, KmtlStatus::Ok as i32);

    // 2. Create two SHM buffers (x and y, 256 floats = 1024 bytes each)
    let n: u32 = 256;
    let (resp, _) = rpc(
        &mut vm,
        &KmtlReqHdr::new(KmtlOpcode::CreateBuffer, client, 0, (n * 4) as u64, 0),
        &[],
        0,
    );
    assert_eq!(resp.status, KmtlStatus::Ok as i32);
    let bx_h = resp.handle;
    let bx_off = resp.arg0;

    let (resp, _) = rpc(
        &mut vm,
        &KmtlReqHdr::new(KmtlOpcode::CreateBuffer, client, 0, (n * 4) as u64, 0),
        &[],
        0,
    );
    assert_eq!(resp.status, KmtlStatus::Ok as i32);
    let by_h = resp.handle;
    let by_off = resp.arg0;

    // Write x and y directly through guest 64-bit PCIe BAR4 MMIO!
    for i in 0..n {
        let xv = (i as f32) * 0.5 + 1.0;
        let yv = (i as f32) * -0.25 + 2.0;
        vm.bus
            .mmio_write(bar4_base + bx_off + (i as u64) * 4, 4, xv.to_bits() as u64);
        vm.bus
            .mmio_write(bar4_base + by_off + (i as u64) * 4, 4, yv.to_bits() as u64);
    }

    // 3. Upload REAL Apple Metal 4.1 `.metallib` via CreateLibraryData!
    let (resp, _) = rpc(
        &mut vm,
        &KmtlReqHdr::new(KmtlOpcode::CreateLibraryData, client, 0, 0, 0),
        REAL_METALLIB,
        4096,
    );
    assert_eq!(resp.status, KmtlStatus::Ok as i32);
    let lib_h = resp.handle;

    // 4. CreateFunction("saxpy_fc") with function constants USE_BIAS=true (id 0), BIAS_VAL=5.5 (id 1)!
    let kname = b"saxpy_fc";
    let mut fn_payload = Vec::new();
    fn_payload.extend_from_slice(
        &KmtlFunctionReq {
            name_len: kname.len() as u32,
            num_constants: 2,
        }
        .encode(),
    );
    fn_payload.extend_from_slice(kname);
    let aligned = align_up_usize(fn_payload.len(), 8).unwrap();
    fn_payload.resize(aligned, 0);
    // Constant 0: USE_BIAS = true (MTLDataTypeBool = 53)
    fn_payload.extend_from_slice(
        &KmtlFuncConst {
            index: 0,
            data_type: 53,
            value_len: 1,
        }
        .encode(),
    );
    fn_payload.push(1u8);
    let aligned = align_up_usize(fn_payload.len(), 8).unwrap();
    fn_payload.resize(aligned, 0);
    // Constant 1: BIAS_VAL = 5.5f32 (MTLDataTypeFloat = 3)
    fn_payload.extend_from_slice(
        &KmtlFuncConst {
            index: 1,
            data_type: 3,
            value_len: 4,
        }
        .encode(),
    );
    fn_payload.extend_from_slice(&5.5f32.to_le_bytes());
    let aligned = align_up_usize(fn_payload.len(), 8).unwrap();
    fn_payload.resize(aligned, 0);

    let (resp, _) = rpc(
        &mut vm,
        &KmtlReqHdr::new(KmtlOpcode::CreateFunction, client, lib_h, 0, 0),
        &fn_payload,
        256,
    );
    assert_eq!(resp.status, KmtlStatus::Ok as i32);
    let fn_h = resp.handle;

    // 5. CreateComputePipeline + CreateQueue
    let (resp, _) = rpc(
        &mut vm,
        &KmtlReqHdr::new(KmtlOpcode::CreateComputePipeline, client, fn_h, 256, 0),
        &[],
        0,
    );
    assert_eq!(resp.status, KmtlStatus::Ok as i32);
    let pso_h = resp.handle;

    let (resp, _) = rpc(
        &mut vm,
        &KmtlReqHdr::new(KmtlOpcode::CreateQueue, client, 0, 0, 0),
        &[],
        0,
    );
    assert_eq!(resp.status, KmtlStatus::Ok as i32);
    let q_h = resp.handle;

    // 6. CommitCommandBuffer executing `saxpy_fc` on real WebGPU!
    let alpha = 3.0f32;
    let mut cmds = Vec::new();
    cmds.extend_from_slice(&KmtlCmd::BeginCompute.encode());
    cmds.extend_from_slice(&KmtlCmd::SetPipeline { pso_handle: pso_h }.encode());
    cmds.extend_from_slice(
        &KmtlCmd::SetBuffer {
            index: 0,
            buf_handle: bx_h,
            offset: 0,
        }
        .encode(),
    );
    cmds.extend_from_slice(
        &KmtlCmd::SetBuffer {
            index: 1,
            buf_handle: by_h,
            offset: 0,
        }
        .encode(),
    );
    cmds.extend_from_slice(
        &KmtlCmd::SetBytes {
            index: 2,
            bytes: alpha.to_le_bytes().to_vec(),
        }
        .encode(),
    );
    cmds.extend_from_slice(
        &KmtlCmd::SetBytes {
            index: 3,
            bytes: n.to_le_bytes().to_vec(),
        }
        .encode(),
    );
    cmds.extend_from_slice(
        &KmtlCmd::DispatchThreads {
            grid: [n as u64, 1, 1],
            threads: [64, 1, 1],
        }
        .encode(),
    );
    cmds.extend_from_slice(&KmtlCmd::EndEncoder.encode());

    let (resp, _) = rpc(
        &mut vm,
        &KmtlReqHdr::new(
            KmtlOpcode::CommitCommandBuffer,
            client,
            q_h,
            KMTL_COMMIT_WAIT_COMPLETED,
            0,
        ),
        &cmds,
        0,
    );
    assert_eq!(resp.status, KmtlStatus::Ok as i32);

    // 7. Read GPU results STRAIGHT OUT OF GUEST 64-BIT SHM BAR4 and verify 100% exactness!
    for i in 0..n {
        let raw_bits = vm.bus.mmio_read(bar4_base + by_off + (i as u64) * 4, 4) as u32;
        let got = f32::from_bits(raw_bits);
        let xv = (i as f32) * 0.5 + 1.0;
        let yv = (i as f32) * -0.25 + 2.0;
        let expected = alpha.mul_add(xv, yv) + 5.5;
        assert!(
            (got - expected).abs() < 1e-5,
            "VirtIO-Metal SHM readback mismatch at {i}: got {got} expected {expected}"
        );
    }
    println!(
        "[FULL STACK PASS] VirtIO-PCI VQ0 + 64-bit SHM BAR4 -> kido-virtio-metal -> air2naga (real Apple .metallib) -> WebGPU (wgpu): {n}/{n} floats verified exact!"
    );
}
