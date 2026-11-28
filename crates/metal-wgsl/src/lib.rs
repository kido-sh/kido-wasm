//! Pure-Rust, zero-LLVM Apple `.metallib` / AIR bitcode -> Naga IR -> WebGPU WGSL
//! (and optional SPIR-V) compute shader translator (`air2naga`).
//!
//! Designed for `wasm32-unknown-unknown` execution inside a browser with zero
//! native C++ dependencies, while producing validated Naga IR that emits both
//! WebGPU WGSL and Vulkan SPIR-V from the exact same frontend.

pub mod air2naga;
pub mod air_ir;
pub mod bitcode;
pub mod bitstream;
pub mod cfg;
pub mod error;
pub mod metallib;

pub use air2naga::{
    lower_kernel, BufferBindingInfo, CompileOptions, FunctionConstantValue, LoweredKernel,
};
pub use error::AirError;
pub use metallib::{
    unwrap_bitcode_slice, MetallibArchive, MetallibFunc, METALLIB_FN_COMPUTE,
    METALLIB_FN_FRAGMENT, METALLIB_FN_VERTEX,
};

/// Compiled WGSL compute shader plus binding metadata.
#[derive(Debug, Clone)]
pub struct CompiledWgsl {
    pub entry_point: String,
    pub workgroup_size: [u32; 3],
    pub bindings: Vec<BufferBindingInfo>,
    pub function_constants: Vec<u32>,
    pub wgsl: String,
}

/// List all compute kernel names present inside an Apple `.metallib` (or FAT Mach-O
/// container wrapping `.metallib`).
pub fn list_metallib_compute_kernels(data: &[u8]) -> Result<Vec<String>, AirError> {
    let archive = MetallibArchive::parse(data)?;
    Ok(archive
        .functions
        .into_iter()
        .filter(|f| f.fn_type == METALLIB_FN_COMPUTE)
        .map(|f| f.name.to_string())
        .collect())
}

/// Emit validated WebGPU WGSL source from a lowered Naga kernel.
pub fn to_wgsl(lowered: &LoweredKernel) -> Result<String, AirError> {
    naga::back::wgsl::write_string(
        &lowered.module,
        &lowered.module_info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .map_err(|e| AirError::Backend(format!("wgsl emit failed: {e}")))
}

/// Emit validated SPIR-V words from the exact same lowered Naga kernel.
///
/// Any pipeline-overridable constants (`@id(N) override`) are automatically
/// resolved to their defaults via `naga::back::pipeline_constants::process_overrides`
/// before SPIR-V generation.
#[cfg(any(feature = "spv", test))]
pub fn to_spirv(lowered: &LoweredKernel) -> Result<Vec<u32>, AirError> {
    let constants = naga::back::PipelineConstants::default();
    let (module, info) = naga::back::pipeline_constants::process_overrides(
        &lowered.module,
        &lowered.module_info,
        Some((naga::ShaderStage::Compute, &lowered.entry_point)),
        &constants,
    )
    .map_err(|e| AirError::Backend(format!("spirv override processing failed: {e}")))?;

    let spv_opts = naga::back::spv::Options {
        lang_version: (1, 3),
        ..Default::default()
    };
    let pipe_opts = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: lowered.entry_point.clone(),
    };
    naga::back::spv::write_vec(&module, &info, &spv_opts, Some(&pipe_opts))
        .map_err(|e| AirError::Backend(format!("spirv emit failed: {e}")))
}

/// Decode raw LLVM AIR bitcode (or `0x0B17C0DE` bitcode wrapper) and lower a
/// named compute kernel into validated `LoweredKernel` (Naga IR).
pub fn compile_air_bitcode(
    bitcode: &[u8],
    kernel_name: &str,
    options: &CompileOptions,
) -> Result<LoweredKernel, AirError> {
    let raw = metallib::unwrap_bitcode_slice(bitcode)?;
    let air = bitcode::parse_bitcode(raw)?;
    lower_kernel(&air, kernel_name, options)
}

/// Parse an Apple `.metallib` container (or raw AIR bitcode), locate the named
/// compute kernel, lower via `air2naga`, validate with `naga::valid::Validator`,
/// and return the validated `LoweredKernel`.
pub fn compile_metallib_kernel_to_naga(
    data: &[u8],
    kernel_name: &str,
    options: &CompileOptions,
) -> Result<LoweredKernel, AirError> {
    if let Ok(raw) = metallib::unwrap_bitcode_slice(data) {
        return compile_air_bitcode(raw, kernel_name, options);
    }
    let archive = MetallibArchive::parse(data)?;
    if let Some(mf) = archive
        .functions
        .iter()
        .find(|f| f.name == kernel_name && f.fn_type == METALLIB_FN_COMPUTE)
        .or_else(|| archive.functions.iter().find(|f| f.name == kernel_name))
    {
        return compile_air_bitcode(mf.bitcode, kernel_name, options);
    }
    Err(AirError::Metallib(format!(
        "compute kernel '{kernel_name}' not found in metallib"
    )))
}

/// End-to-end convenience entry point: Apple `.metallib` -> validated WebGPU WGSL.
pub fn compile_metallib_kernel_to_wgsl(
    data: &[u8],
    kernel_name: &str,
    options: &CompileOptions,
) -> Result<CompiledWgsl, AirError> {
    let lowered = compile_metallib_kernel_to_naga(data, kernel_name, options)?;
    let wgsl = to_wgsl(&lowered)?;
    Ok(CompiledWgsl {
        entry_point: lowered.entry_point,
        workgroup_size: lowered.workgroup_size,
        bindings: lowered.bindings,
        function_constants: lowered.function_constants,
        wgsl,
    })
}
