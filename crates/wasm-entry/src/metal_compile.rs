//! AIR2-to-WGSL metallib shader/kernel caching, reflection, and compilation FFI.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use air2_naga::{
    compile_metallib_shader_to_wgsl, CompileOptions, FunctionConstantValue, MetallibArchive,
    ShaderStageKind, SubgroupMatrixTier, TextureAccess, TextureDim, TextureSampleKind,
    METALLIB_FN_COMPUTE, METALLIB_FN_FRAGMENT, METALLIB_FN_VERTEX,
};
use kido_virtio_metal::{
    KMTL_FN_TYPE_FRAGMENT, KMTL_FN_TYPE_KERNEL, KMTL_FN_TYPE_VERTEX, KMTL_MAX_OUT_PAYLOAD,
};

use crate::{
    checked_slice, try_with_state, RuntimeState, MAX_CACHED_METAL_LIBS, MAX_DYNAMIC_TG_BYTES,
    MAX_METALLIB_FFI_BYTES, MAX_METAL_CONSTS_FFI_BYTES, MAX_TOTAL_CACHED_METAL_BYTES,
    WEBGPU_MATRIX_TIER_BASELINE, WEBGPU_MATRIX_TIER_SUBGROUPS, WEBGPU_MATRIX_TIER_SUBGROUP_MATRIX,
};

fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn parse_wasm_function_constants(
    raw: &[u8],
) -> Result<BTreeMap<u32, FunctionConstantValue>, String> {
    let mut map = BTreeMap::new();
    if raw.is_empty() {
        return Ok(map);
    }
    if raw.len() < 4 {
        return Err("truncated function constants header".to_string());
    }
    let count = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
    if count > 256 {
        return Err("too many function constants".to_string());
    }
    let mut pos = 4usize;
    for _ in 0..count {
        if raw.len().saturating_sub(pos) < 12 {
            return Err("truncated function constant entry".to_string());
        }
        let index = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap());
        let data_type = u32::from_le_bytes(raw[pos + 4..pos + 8].try_into().unwrap());
        let val_len = u32::from_le_bytes(raw[pos + 8..pos + 12].try_into().unwrap()) as usize;
        pos += 12;
        if val_len > raw.len().saturating_sub(pos) {
            return Err("truncated function constant value".to_string());
        }
        let val = &raw[pos..pos + val_len];
        pos += val_len;
        let parsed = match data_type {
            // MTLDataTypeBool (53)
            53 if val.len() == 1 => FunctionConstantValue::Bool(val[0] != 0),
            // MTLDataTypeFloat (3)
            3 if val.len() == 4 => FunctionConstantValue::F32(f32::from_le_bytes([
                val[0], val[1], val[2], val[3],
            ])),
            // MTLDataTypeInt (29)
            29 if val.len() == 4 => FunctionConstantValue::I32(i32::from_le_bytes([
                val[0], val[1], val[2], val[3],
            ])),
            // MTLDataTypeUInt (33)
            33 if val.len() == 4 => FunctionConstantValue::U32(u32::from_le_bytes([
                val[0], val[1], val[2], val[3],
            ])),
            // MTLDataTypeShort (37)
            37 if val.len() == 2 => {
                FunctionConstantValue::I32(i16::from_le_bytes([val[0], val[1]]) as i32)
            }
            // MTLDataTypeUShort (41)
            41 if val.len() == 2 => {
                FunctionConstantValue::U32(u16::from_le_bytes([val[0], val[1]]) as u32)
            }
            // MTLDataTypeChar (45)
            45 if val.len() == 1 => FunctionConstantValue::I32((val[0] as i8) as i32),
            // MTLDataTypeUChar (49)
            49 if val.len() == 1 => FunctionConstantValue::U32(val[0] as u32),
            // MTLDataTypeLong (81)
            81 if val.len() == 8 => FunctionConstantValue::I64(i64::from_le_bytes([
                val[0], val[1], val[2], val[3], val[4], val[5], val[6], val[7],
            ])),
            // MTLDataTypeULong (82)
            82 if val.len() == 8 => FunctionConstantValue::U64(u64::from_le_bytes([
                val[0], val[1], val[2], val[3], val[4], val[5], val[6], val[7],
            ])),
            _ => {
                return Err(format!(
                    "unsupported function constant data_type={data_type} len={}",
                    val.len()
                ));
            }
        };
        map.insert(index, parsed);
    }
    Ok(map)
}

const MAX_VARYING_LOCS_FFI_BYTES: usize = 16 * 1024;

fn is_binary_air_payload(data: &[u8]) -> bool {
    if data.len() < 4 {
        return false;
    }
    matches!(
        &data[..4],
        b"MTLB"
            | [0xca, 0xfe, 0xba, 0xbe]
            | [0xbe, 0xba, 0xfe, 0xca]
            | [0xde, 0xc0, 0x17, 0x0b]
            | [0x42, 0x43, 0xc0, 0xde]
    ) || std::str::from_utf8(data).is_err()
}

fn stage_hint_from_kmtl(stage: u32) -> Result<Option<ShaderStageKind>, String> {
    match stage {
        0 => Ok(None),
        KMTL_FN_TYPE_VERTEX => Ok(Some(ShaderStageKind::Vertex)),
        KMTL_FN_TYPE_FRAGMENT => Ok(Some(ShaderStageKind::Fragment)),
        KMTL_FN_TYPE_KERNEL => Ok(Some(ShaderStageKind::Compute)),
        other => Err(format!("unsupported shader stage {other}")),
    }
}

fn kmtl_fn_type_from_stage(stage: ShaderStageKind) -> u32 {
    match stage {
        ShaderStageKind::Vertex => KMTL_FN_TYPE_VERTEX,
        ShaderStageKind::Fragment => KMTL_FN_TYPE_FRAGMENT,
        ShaderStageKind::Compute => KMTL_FN_TYPE_KERNEL,
    }
}

fn kmtl_fn_type_from_metallib(fn_type: u8) -> Option<u32> {
    match fn_type {
        METALLIB_FN_VERTEX => Some(KMTL_FN_TYPE_VERTEX),
        METALLIB_FN_FRAGMENT => Some(KMTL_FN_TYPE_FRAGMENT),
        METALLIB_FN_COMPUTE => Some(KMTL_FN_TYPE_KERNEL),
        _ => None,
    }
}

fn parse_wasm_varying_locations(raw: &[u8]) -> Result<BTreeMap<String, u32>, String> {
    let mut map = BTreeMap::new();
    if raw.is_empty() {
        return Ok(map);
    }
    let text = std::str::from_utf8(raw)
        .map_err(|_| "varying_locations payload is not valid UTF-8".to_string())?;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if map.len() >= 256 {
            return Err("too many varying location overrides".to_string());
        }
        let Some((key, val)) = trimmed.rsplit_once('=') else {
            return Err(format!("invalid varying location entry '{trimmed}'"));
        };
        let key = key.trim();
        if key.is_empty() {
            return Err("empty varying location key".to_string());
        }
        let loc: u32 = val
            .trim()
            .parse()
            .map_err(|_| format!("invalid varying location value for '{key}'"))?;
        if loc > 64 {
            return Err(format!("varying location {loc} out of range"));
        }
        map.insert(key.to_string(), loc);
    }
    Ok(map)
}

fn texture_view_dimension(dim: TextureDim, is_storage: bool) -> &'static str {
    match dim {
        TextureDim::D1 => "1d",
        TextureDim::D1Array => "2d-array",
        TextureDim::D2 | TextureDim::D2Ms => "2d",
        TextureDim::D2Array => "2d-array",
        TextureDim::D3 => "3d",
        TextureDim::Cube => {
            if is_storage {
                "2d-array"
            } else {
                "cube"
            }
        }
        TextureDim::CubeArray => {
            if is_storage {
                "2d-array"
            } else {
                "cube-array"
            }
        }
    }
}

fn texture_sample_type(sample_kind: TextureSampleKind, multisampled: bool) -> &'static str {
    match sample_kind {
        TextureSampleKind::Depth => "depth",
        TextureSampleKind::Uint => "uint",
        TextureSampleKind::Sint => "sint",
        TextureSampleKind::Float | TextureSampleKind::Half => {
            if multisampled {
                "unfilterable-float"
            } else {
                "float"
            }
        }
    }
}

fn storage_texture_access(access: TextureAccess) -> &'static str {
    match access {
        TextureAccess::Read => "read-only",
        TextureAccess::ReadWrite => "read-write",
        TextureAccess::Write | TextureAccess::Sample => "write-only",
    }
}

fn list_metallib_names_nul(data: &[u8]) -> Result<Vec<u8>, String> {
    let archive = MetallibArchive::parse(data).map_err(|e| e.to_string())?;
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for f in archive.functions {
        if kmtl_fn_type_from_metallib(f.fn_type).is_none() {
            continue;
        }
        if f.name.is_empty() || !seen.insert(f.name) {
            continue;
        }
        if out.len().saturating_add(f.name.len() + 1) > KMTL_MAX_OUT_PAYLOAD {
            break;
        }
        out.extend_from_slice(f.name.as_bytes());
        out.push(0);
    }
    Ok(out)
}

fn list_metallib_functions_json(data: &[u8]) -> Result<Vec<u8>, String> {
    let archive = MetallibArchive::parse(data).map_err(|e| e.to_string())?;
    let mut json = String::from("[");
    let mut first = true;
    for f in archive.functions {
        let Some(stage) = kmtl_fn_type_from_metallib(f.fn_type) else {
            continue;
        };
        if f.name.is_empty() {
            continue;
        }
        if !first {
            json.push(',');
        }
        first = false;
        json.push_str("{\"name\":");
        push_json_escaped(&mut json, f.name);
        let _ = write!(json, ",\"stage\":{stage}}}");
    }
    json.push(']');
    Ok(json.into_bytes())
}

#[allow(clippy::too_many_arguments)]
fn compile_metallib_slice_to_json(
    data: &[u8],
    name: &str,
    stage_hint: Option<ShaderStageKind>,
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
    consts_raw: &[u8],
    varying_locs_raw: &[u8],
    dynamic_threadgroup_bytes: u32,
    matrix_tier: u32,
    grid_size: Option<[u32; 3]>,
) -> Result<Vec<u8>, String> {
    if wg_x == 0
        || wg_y == 0
        || wg_z == 0
        || wg_x > 1024
        || wg_y > 1024
        || wg_z > 64
        || (wg_x as u64)
            .saturating_mul(wg_y as u64)
            .saturating_mul(wg_z as u64)
            > 1024
    {
        return Err("workgroup size dimensions out of valid range".to_string());
    }
    if dynamic_threadgroup_bytes > MAX_DYNAMIC_TG_BYTES {
        return Err(format!(
            "dynamic threadgroup memory {dynamic_threadgroup_bytes} exceeds {MAX_DYNAMIC_TG_BYTES} bytes"
        ));
    }
    if matrix_tier > WEBGPU_MATRIX_TIER_BASELINE {
        return Err(format!("invalid WebGPU matrix tier {matrix_tier}"));
    }
    let normalized_tg_bytes = if dynamic_threadgroup_bytes == 0 {
        0
    } else {
        dynamic_threadgroup_bytes.next_multiple_of(4)
    };
    let function_constants = parse_wasm_function_constants(consts_raw)?;
    let varying_locations = parse_wasm_varying_locations(varying_locs_raw)?;
    let wgsl_matrix_tier = match matrix_tier {
        WEBGPU_MATRIX_TIER_SUBGROUP_MATRIX => SubgroupMatrixTier::SubgroupMatrix,
        WEBGPU_MATRIX_TIER_SUBGROUPS => SubgroupMatrixTier::Subgroups,
        WEBGPU_MATRIX_TIER_BASELINE => SubgroupMatrixTier::Baseline,
        _ => return Err(format!("invalid WebGPU matrix tier {matrix_tier}")),
    };
    let opts = CompileOptions {
        workgroup_size: [wg_x, wg_y, wg_z],
        function_constants,
        varying_locations,
        dynamic_threadgroup_bytes: normalized_tg_bytes,
        matrix_tier: wgsl_matrix_tier,
        grid_size,
        ..Default::default()
    };
    let compiled =
        compile_metallib_shader_to_wgsl(data, name, stage_hint, &opts).map_err(|e| e.to_string())?;
    let stage_u32 = kmtl_fn_type_from_stage(compiled.stage);

    let mut json = String::with_capacity(compiled.wgsl.len() + 512);
    json.push_str("{\"entryPoint\":");
    push_json_escaped(&mut json, &compiled.entry_point);
    let _ = write!(
        json,
        ",\"stage\":{},\"matrixTier\":{},\"workgroupSize\":[{},{},{}],\"bindings\":[",
        stage_u32,
        matrix_tier,
        compiled.workgroup_size[0],
        compiled.workgroup_size[1],
        compiled.workgroup_size[2]
    );
    let mut binding_count = 0usize;
    for b in &compiled.bindings {
        if binding_count > 0 {
            json.push(',');
        }
        binding_count += 1;
        let buffer_type = if b.read_only {
            "read-only-storage"
        } else {
            "storage"
        };
        let _ = write!(
            json,
            "{{\"kind\":\"buffer\",\"group\":{},\"binding\":{},\"readOnly\":{},\"atomic\":{},\"bufferType\":\"{}\"}}",
            b.group, b.binding, b.read_only, b.atomic, buffer_type
        );
    }
    for t in &compiled.graphics.textures {
        if binding_count > 0 {
            json.push(',');
        }
        binding_count += 1;
        let view_dim = texture_view_dimension(t.dim, t.is_storage);
        if t.is_storage {
            let fmt = t
                .storage_format
                .map(|sf| format!("{sf:?}").to_ascii_lowercase())
                .unwrap_or_else(|| "rgba32float".to_string());
            let access = storage_texture_access(t.access);
            let _ = write!(
                json,
                "{{\"kind\":\"storageTexture\",\"group\":{},\"binding\":{},\"viewDimension\":\"{}\",\"format\":\"{}\",\"access\":\"{}\"}}",
                t.group, t.binding, view_dim, fmt, access
            );
        } else {
            let multisampled = t.dim == TextureDim::D2Ms;
            let sample_type = texture_sample_type(t.sample_kind, multisampled);
            let _ = write!(
                json,
                "{{\"kind\":\"texture\",\"group\":{},\"binding\":{},\"viewDimension\":\"{}\",\"sampleType\":\"{}\",\"multisampled\":{}}}",
                t.group, t.binding, view_dim, sample_type, multisampled
            );
        }
    }
    for s in &compiled.graphics.samplers {
        if binding_count > 0 {
            json.push(',');
        }
        binding_count += 1;
        let sampler_type = if s.comparison {
            "comparison"
        } else {
            "filtering"
        };
        let _ = write!(
            json,
            "{{\"kind\":\"sampler\",\"group\":{},\"binding\":{},\"samplerType\":\"{}\",\"isConstexpr\":{}}}",
            s.group, s.binding, sampler_type, s.is_constexpr
        );
    }
    let _ = write!(
        json,
        "],\"graphics\":{{\"bindGroup\":{},\"writesDepth\":{},\"earlyFragmentTests\":{},\"vertexInputMask\":{},\"colorOutputMask\":{},\"textureMask\":{},\"samplerMask\":{},\"varyingLocations\":{{",
        compiled.graphics.bind_group,
        compiled.graphics.writes_depth,
        compiled.graphics.early_fragment_tests,
        compiled.graphics.vertex_input_mask(),
        compiled.graphics.color_output_mask(),
        compiled.texture_mask(),
        compiled.sampler_mask()
    );
    for (i, (k, loc)) in compiled.graphics.varying_location_map().iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        push_json_escaped(&mut json, k);
        let _ = write!(json, ":{loc}");
    }
    json.push_str("}},\"wgsl\":");
    push_json_escaped(&mut json, &compiled.wgsl);
    json.push('}');
    Ok(json.into_bytes())
}

/// Register and cache an Apple `.metallib` blob under `handle` in Wasm memory,
/// returning its NUL-separated compute kernel list in `vm_metal_compile_out_ptr()`.
/// Avoids copying multi-megabyte libraries across the JS/Wasm boundary on every compile.
///
/// # Safety
/// `data_ptr` must be valid for `data_len` readable bytes when `data_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_metal_register_library(
    handle: u64,
    data_ptr: *const u8,
    data_len: usize,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.metal_compile_out.clear();
        if data_len == 0 {
            return st.set_error("empty metallib payload".to_string());
        }
        let data = match unsafe { checked_slice(data_ptr, data_len, MAX_METALLIB_FFI_BYTES) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let replacing_len = st.metal_libraries.get(&handle).map_or(0, Vec::len);
        if replacing_len == 0 && st.metal_libraries.len() >= MAX_CACHED_METAL_LIBS {
            return st.set_error(format!(
                "cached metallib limit ({MAX_CACHED_METAL_LIBS}) exceeded"
            ));
        }
        let cur_total: usize = st.metal_libraries.values().map(Vec::len).sum();
        let next_total = cur_total.saturating_sub(replacing_len).saturating_add(data.len());
        if next_total > MAX_TOTAL_CACHED_METAL_BYTES {
            return st.set_error(format!(
                "cached metallib memory {next_total} exceeds {MAX_TOTAL_CACHED_METAL_BYTES} bytes"
            ));
        }
        let out = match list_metallib_names_nul(data) {
            Ok(v) => v,
            Err(e) => return st.set_error(e),
        };
        let Ok(len_i32) = i32::try_from(out.len()) else {
            return st.set_error("kernel name list exceeds i32".to_string());
        };
        st.metal_libraries.insert(handle, data.to_vec());
        st.metal_compile_out = out;
        len_i32
    })
}

/// Release a cached Apple `.metallib` previously registered with `vm_metal_register_library`.
#[no_mangle]
pub extern "C" fn vm_metal_unregister_library(handle: u64) {
    try_with_state((), |st| {
        st.metal_libraries.remove(&handle);
    });
}

/// Byte length of a cached `.metallib` previously registered under `handle` (0 if absent).
#[no_mangle]
pub extern "C" fn vm_metal_get_library_len(handle: u64) -> usize {
    try_with_state(0, |st| st.metal_libraries.get(&handle).map_or(0, Vec::len))
}

/// Pointer to a cached `.metallib` previously registered under `handle` (null if absent).
#[no_mangle]
pub extern "C" fn vm_metal_get_library_ptr(handle: u64) -> *const u8 {
    try_with_state(std::ptr::null(), |st| {
        st.metal_libraries
            .get(&handle)
            .map_or(std::ptr::null(), Vec::as_ptr)
    })
}

/// List all shader functions (`vertex=1`, `fragment=2`, `compute=3`) in a cached `.metallib`
/// as JSON `[{"name":"...","stage":1|2|3},...]`, stored in `vm_metal_compile_out_ptr()`.
#[no_mangle]
pub extern "C" fn vm_metal_list_library_functions(lib_handle: u64) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.metal_compile_out.clear();
        let Some(data) = st.metal_libraries.get(&lib_handle) else {
            return st.set_error(format!("unknown cached metallib handle {lib_handle}"));
        };
        let out = match list_metallib_functions_json(data) {
            Ok(v) => v,
            Err(e) => return st.set_error(e),
        };
        let Ok(len_i32) = i32::try_from(out.len()) else {
            return st.set_error("library function JSON exceeds i32".to_string());
        };
        st.metal_compile_out = out;
        len_i32
    })
}

/// Compile a compute kernel from a cached `.metallib` registered under `lib_handle`
/// with explicit function constants and negotiated WebGPU `matrix_tier` (0=T0, 1=T1, 2=T2).
/// Returns JSON byte length (`>= 0`) stored in `vm_metal_compile_out_ptr()`, or `-1` on error.
///
/// # Safety
/// All non-zero-length pointer/length pairs must point to valid readable linear memory.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vm_metal_compile_library_kernel(
    lib_handle: u64,
    name_ptr: *const u8,
    name_len: usize,
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
    consts_ptr: *const u8,
    consts_len: usize,
    dynamic_threadgroup_bytes: u32,
    matrix_tier: u32,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.metal_compile_out.clear();
        if name_len == 0 {
            return st.set_error("empty kernel name".to_string());
        }
        let name_bytes = match unsafe { checked_slice(name_ptr, name_len, 256) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let Ok(name) = std::str::from_utf8(name_bytes) else {
            return st.set_error("kernel name is not valid UTF-8".to_string());
        };
        let consts_raw =
            match unsafe { checked_slice(consts_ptr, consts_len, MAX_METAL_CONSTS_FFI_BYTES) } {
                Ok(s) => s,
                Err(e) => return st.set_error(e.to_string()),
            };
        let Some(data) = st.metal_libraries.get(&lib_handle) else {
            return st.set_error(format!("unknown cached metallib handle {lib_handle}"));
        };
        let bytes = match compile_metallib_slice_to_json(
            data,
            name,
            Some(ShaderStageKind::Compute),
            wg_x,
            wg_y,
            wg_z,
            consts_raw,
            &[],
            dynamic_threadgroup_bytes,
            matrix_tier,
            None,
        ) {
            Ok(b) => b,
            Err(e) => return st.set_error(e),
        };
        let Ok(len_i32) = i32::try_from(bytes.len()) else {
            return st.set_error("compiled JSON exceeds i32".to_string());
        };
        st.metal_compile_out = bytes;
        len_i32
    })
}

/// Compile a compute kernel from a cached `.metallib` with optional exact Metal
/// `dispatchThreads` non-uniform grid bounds (`grid_x/y/z == 0` disables bounds).
///
/// # Safety
/// All non-zero-length pointer/length pairs must point to valid readable linear memory.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vm_metal_compile_library_kernel_grid(
    lib_handle: u64,
    name_ptr: *const u8,
    name_len: usize,
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
    consts_ptr: *const u8,
    consts_len: usize,
    dynamic_threadgroup_bytes: u32,
    matrix_tier: u32,
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.metal_compile_out.clear();
        if name_len == 0 {
            return st.set_error("empty kernel name".to_string());
        }
        let name_bytes = match unsafe { checked_slice(name_ptr, name_len, 256) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let Ok(name) = std::str::from_utf8(name_bytes) else {
            return st.set_error("kernel name is not valid UTF-8".to_string());
        };
        let consts_raw =
            match unsafe { checked_slice(consts_ptr, consts_len, MAX_METAL_CONSTS_FFI_BYTES) } {
                Ok(s) => s,
                Err(e) => return st.set_error(e.to_string()),
            };
        let Some(data) = st.metal_libraries.get(&lib_handle) else {
            return st.set_error(format!("unknown cached metallib handle {lib_handle}"));
        };
        let grid_size = if grid_x > 0 && grid_y > 0 && grid_z > 0 {
            Some([grid_x, grid_y, grid_z])
        } else {
            None
        };
        let bytes = match compile_metallib_slice_to_json(
            data,
            name,
            Some(ShaderStageKind::Compute),
            wg_x,
            wg_y,
            wg_z,
            consts_raw,
            &[],
            dynamic_threadgroup_bytes,
            matrix_tier,
            grid_size,
        ) {
            Ok(b) => b,
            Err(e) => return st.set_error(e),
        };
        let Ok(len_i32) = i32::try_from(bytes.len()) else {
            return st.set_error("compiled JSON exceeds i32".to_string());
        };
        st.metal_compile_out = bytes;
        len_i32
    })
}

#[allow(clippy::too_many_arguments)]
fn compile_cached_library_shader_impl(
    st: &mut RuntimeState,
    lib_handle: u64,
    name: &str,
    stage: u32,
    consts_raw: &[u8],
    varying_locs_raw: &[u8],
    matrix_tier: u32,
) -> i32 {
    let stage_hint = match stage_hint_from_kmtl(stage) {
        Ok(h) => h,
        Err(e) => return st.set_error(e),
    };
    let Some(data) = st.metal_libraries.get(&lib_handle) else {
        return st.set_error(format!("unknown cached library handle {lib_handle}"));
    };
    if is_binary_air_payload(data) || stage == KMTL_FN_TYPE_KERNEL {
        let bytes = match compile_metallib_slice_to_json(
            data,
            name,
            stage_hint,
            64,
            1,
            1,
            consts_raw,
            varying_locs_raw,
            0,
            matrix_tier,
            None,
        ) {
            Ok(b) => b,
            Err(e) => return st.set_error(e),
        };
        let Ok(len_i32) = i32::try_from(bytes.len()) else {
            return st.set_error("compiled JSON exceeds i32".to_string());
        };
        st.metal_compile_out = bytes;
        return len_i32;
    }
    if let Ok(wgsl_src) = std::str::from_utf8(data) {
        let mut json = String::with_capacity(wgsl_src.len() + 128);
        json.push_str("{\"entryPoint\":");
        push_json_escaped(&mut json, name);
        let _ = write!(json, ",\"stage\":{stage},\"bindings\":[],\"wgsl\":");
        push_json_escaped(&mut json, wgsl_src);
        json.push('}');
        let bytes = json.into_bytes();
        let Ok(len_i32) = i32::try_from(bytes.len()) else {
            return st.set_error("WGSL JSON exceeds i32".to_string());
        };
        st.metal_compile_out = bytes;
        return len_i32;
    }
    st.set_error("unsupported binary graphics library payload".to_string())
}

/// Compile a vertex (`stage=1`), fragment (`stage=2`), compute (`stage=3`), or auto-detected
/// (`stage=0`) shader from a cached library registered under `lib_handle`.
///
/// Binary `.metallib` / AIR shaders compile via `air2-naga` (`compile_metallib_shader_to_wgsl`)
/// emitting complete buffer/texture/sampler bindings and `GraphicsReflection` metadata; direct WGSL
/// libraries pass through with metadata.
///
/// # Safety
/// All non-zero-length pointer/length pairs must point to valid readable linear memory.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vm_metal_compile_library_shader(
    lib_handle: u64,
    name_ptr: *const u8,
    name_len: usize,
    stage: u32,
    consts_ptr: *const u8,
    consts_len: usize,
    matrix_tier: u32,
) -> i32 {
    unsafe {
        vm_metal_compile_library_shader_with_varyings(
            lib_handle,
            name_ptr,
            name_len,
            stage,
            consts_ptr,
            consts_len,
            std::ptr::null(),
            0,
            matrix_tier,
        )
    }
}

/// Compile a vertex (`stage=1`), fragment (`stage=2`), compute (`stage=3`), or auto-detected
/// (`stage=0`) shader from a cached library with optional newline-separated `key=loc` inter-stage
/// varying location overrides (matching `CompileOptions::varying_locations`).
///
/// # Safety
/// All non-zero-length pointer/length pairs must point to valid readable linear memory.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vm_metal_compile_library_shader_with_varyings(
    lib_handle: u64,
    name_ptr: *const u8,
    name_len: usize,
    stage: u32,
    consts_ptr: *const u8,
    consts_len: usize,
    varying_locs_ptr: *const u8,
    varying_locs_len: usize,
    matrix_tier: u32,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.metal_compile_out.clear();
        if name_len == 0 {
            return st.set_error("empty shader entry point name".to_string());
        }
        let name_bytes = match unsafe { checked_slice(name_ptr, name_len, 256) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let Ok(name) = std::str::from_utf8(name_bytes) else {
            return st.set_error("shader name is not valid UTF-8".to_string());
        };
        let consts_raw =
            match unsafe { checked_slice(consts_ptr, consts_len, MAX_METAL_CONSTS_FFI_BYTES) } {
                Ok(s) => s,
                Err(e) => return st.set_error(e.to_string()),
            };
        let varying_locs_raw = match unsafe {
            checked_slice(varying_locs_ptr, varying_locs_len, MAX_VARYING_LOCS_FFI_BYTES)
        } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        compile_cached_library_shader_impl(
            st,
            lib_handle,
            name,
            stage,
            consts_raw,
            varying_locs_raw,
            matrix_tier,
        )
    })
}

/// List all shader function names (`vertex`, `fragment`, `compute`) inside an Apple `.metallib`
/// as NUL-separated UTF-8 bytes.
/// Returns byte length (`>= 0`) stored in `vm_metal_compile_out_ptr()`, or `-1` on error.
///
/// # Safety
/// `data_ptr` must be valid for `data_len` readable bytes when `data_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_metal_list_metallib_kernels(
    data_ptr: *const u8,
    data_len: usize,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.metal_compile_out.clear();
        if data_len == 0 {
            return st.set_error("empty metallib payload".to_string());
        }
        let data = match unsafe { checked_slice(data_ptr, data_len, MAX_METALLIB_FFI_BYTES) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let out = match list_metallib_names_nul(data) {
            Ok(v) => v,
            Err(e) => return st.set_error(e),
        };
        let Ok(len_i32) = i32::try_from(out.len()) else {
            return st.set_error("kernel name list exceeds i32".to_string());
        };
        st.metal_compile_out = out;
        len_i32
    })
}

/// Translate an Apple `.metallib` compute kernel to validated WebGPU WGSL + JSON metadata via `air2-naga`.
/// Returns JSON byte length (`>= 0`) stored in `vm_metal_compile_out_ptr()`, or `-1` on error.
///
/// # Safety
/// All non-zero-length pointer/length pairs must point to valid readable linear memory.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vm_metal_compile_metallib(
    data_ptr: *const u8,
    data_len: usize,
    name_ptr: *const u8,
    name_len: usize,
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
    consts_ptr: *const u8,
    consts_len: usize,
    dynamic_threadgroup_bytes: u32,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.metal_compile_out.clear();
        if data_len == 0 || name_len == 0 {
            return st.set_error("empty metallib or kernel name".to_string());
        }
        let data = match unsafe { checked_slice(data_ptr, data_len, MAX_METALLIB_FFI_BYTES) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let name_bytes = match unsafe { checked_slice(name_ptr, name_len, 256) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let Ok(name) = std::str::from_utf8(name_bytes) else {
            return st.set_error("kernel name is not valid UTF-8".to_string());
        };
        let consts_raw =
            match unsafe { checked_slice(consts_ptr, consts_len, MAX_METAL_CONSTS_FFI_BYTES) } {
                Ok(s) => s,
                Err(e) => return st.set_error(e.to_string()),
            };
        let bytes = match compile_metallib_slice_to_json(
            data,
            name,
            Some(ShaderStageKind::Compute),
            wg_x,
            wg_y,
            wg_z,
            consts_raw,
            &[],
            dynamic_threadgroup_bytes,
            WEBGPU_MATRIX_TIER_BASELINE,
            None,
        ) {
            Ok(b) => b,
            Err(e) => return st.set_error(e),
        };
        let Ok(len_i32) = i32::try_from(bytes.len()) else {
            return st.set_error("compiled JSON exceeds i32".to_string());
        };
        st.metal_compile_out = bytes;
        len_i32
    })
}

/// Pointer to output from `vm_metal_list_metallib_kernels` or `vm_metal_compile_metallib`.
#[no_mangle]
pub extern "C" fn vm_metal_compile_out_ptr() -> *const u8 {
    try_with_state(std::ptr::null(), |st| st.metal_compile_out.as_ptr())
}
