//! Stage G1 graphics wire structs matching `kido/vmm/kmtl_proto.h` byte-for-byte.

pub const KMTL_MAX_TEXTURE_SLOTS: u32 = 128;
pub const KMTL_MAX_SAMPLER_SLOTS: u32 = 16;
pub const KMTL_MAX_COLOR_ATTACHMENTS: usize = 8;
pub const KMTL_MAX_VERTEX_ATTRS: u32 = 31;
pub const KMTL_MAX_VERTEX_LAYOUTS: u32 = 31;
pub const KMTL_MAX_VIEWPORTS: u32 = 16;
pub const KMTL_MAX_SCISSORS: u32 = 16;

pub const KMTL_MAX_TEXTURES_PER_CLIENT: usize = 16384;
pub const KMTL_MAX_SAMPLERS_PER_CLIENT: usize = 1024;
pub const KMTL_MAX_DEPTH_STENCILS_PER_CLIENT: usize = 1024;
pub const KMTL_MAX_RENDER_PSOS_PER_CLIENT: usize = 4096;

pub const KMTL_TEX_DESC_FLAG_SWIZZLE: u32 = 1 << 0;
pub const KMTL_TEX_DESC_FLAG_VIEW: u32 = 1 << 1;

pub const KMTL_RPSO_FLAG_ALPHA_TO_COVERAGE: u32 = 1 << 0;
pub const KMTL_RPSO_FLAG_ALPHA_TO_ONE: u32 = 1 << 1;
pub const KMTL_RPSO_FLAG_RASTER_ENABLED: u32 = 1 << 2;
pub const KMTL_VERTEX_STRIDE_DYNAMIC: u32 = u32::MAX;

pub const KMTL_CMD_SAMPLER_FLAG_LOD_CLAMP: u32 = 1 << 0;

pub const KMTL_FN_TYPE_VERTEX: u32 = 1;
pub const KMTL_FN_TYPE_FRAGMENT: u32 = 2;
pub const KMTL_FN_TYPE_KERNEL: u32 = 3;

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> Option<u16> {
    let slice: [u8; 2] = b.get(off..off.checked_add(2)?)?.try_into().ok()?;
    Some(u16::from_le_bytes(slice))
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> Option<u32> {
    let slice: [u8; 4] = b.get(off..off.checked_add(4)?)?.try_into().ok()?;
    Some(u32::from_le_bytes(slice))
}

#[inline]
fn read_f32_le(b: &[u8], off: usize) -> Option<f32> {
    Some(f32::from_bits(read_u32_le(b, off)?))
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> Option<u64> {
    let slice: [u8; 8] = b.get(off..off.checked_add(8)?)?.try_into().ok()?;
    Some(u64::from_le_bytes(slice))
}

#[inline]
fn read_f64_le(b: &[u8], off: usize) -> Option<f64> {
    Some(f64::from_bits(read_u64_le(b, off)?))
}

/// Payload for `KMTL_OP_CREATE_TEXTURE` (80 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KmtlTextureDesc {
    pub texture_type: u32,
    pub pixel_format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mipmap_level_count: u32,
    pub sample_count: u32,
    pub array_length: u32,
    pub resource_options: u32,
    pub storage_mode: u32,
    pub usage: u32,
    pub allow_gpu_optimized: u32,
    pub parent_handle: u64,
    pub base_level: u32,
    pub level_count: u32,
    pub base_slice: u32,
    pub slice_count: u32,
    pub swizzle: [u8; 4],
    pub flags: u32,
}

impl KmtlTextureDesc {
    pub const WIRE_LEN: usize = 80;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..4].copy_from_slice(&self.texture_type.to_le_bytes());
        out[4..8].copy_from_slice(&self.pixel_format.to_le_bytes());
        out[8..12].copy_from_slice(&self.width.to_le_bytes());
        out[12..16].copy_from_slice(&self.height.to_le_bytes());
        out[16..20].copy_from_slice(&self.depth.to_le_bytes());
        out[20..24].copy_from_slice(&self.mipmap_level_count.to_le_bytes());
        out[24..28].copy_from_slice(&self.sample_count.to_le_bytes());
        out[28..32].copy_from_slice(&self.array_length.to_le_bytes());
        out[32..36].copy_from_slice(&self.resource_options.to_le_bytes());
        out[36..40].copy_from_slice(&self.storage_mode.to_le_bytes());
        out[40..44].copy_from_slice(&self.usage.to_le_bytes());
        out[44..48].copy_from_slice(&self.allow_gpu_optimized.to_le_bytes());
        out[48..56].copy_from_slice(&self.parent_handle.to_le_bytes());
        out[56..60].copy_from_slice(&self.base_level.to_le_bytes());
        out[60..64].copy_from_slice(&self.level_count.to_le_bytes());
        out[64..68].copy_from_slice(&self.base_slice.to_le_bytes());
        out[68..72].copy_from_slice(&self.slice_count.to_le_bytes());
        out[72..76].copy_from_slice(&self.swizzle);
        out[76..80].copy_from_slice(&self.flags.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            texture_type: read_u32_le(b, 0)?,
            pixel_format: read_u32_le(b, 4)?,
            width: read_u32_le(b, 8)?,
            height: read_u32_le(b, 12)?,
            depth: read_u32_le(b, 16)?,
            mipmap_level_count: read_u32_le(b, 20)?,
            sample_count: read_u32_le(b, 24)?,
            array_length: read_u32_le(b, 28)?,
            resource_options: read_u32_le(b, 32)?,
            storage_mode: read_u32_le(b, 36)?,
            usage: read_u32_le(b, 40)?,
            allow_gpu_optimized: read_u32_le(b, 44)?,
            parent_handle: read_u64_le(b, 48)?,
            base_level: read_u32_le(b, 56)?,
            level_count: read_u32_le(b, 60)?,
            base_slice: read_u32_le(b, 64)?,
            slice_count: read_u32_le(b, 68)?,
            swizzle: [b[72], b[73], b[74], b[75]],
            flags: read_u32_le(b, 76)?,
        })
    }
}

/// Header for `KMTL_OP_TEXTURE_REPLACE_REGION` and `KMTL_OP_TEXTURE_GET_BYTES` (64 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KmtlTexRegionReq {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mipmap_level: u32,
    pub slice: u32,
    pub bytes_per_row: u64,
    pub bytes_per_image: u64,
    pub data_len: u64,
    pub flags: u32,
}

impl KmtlTexRegionReq {
    pub const WIRE_LEN: usize = 64;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..4].copy_from_slice(&self.x.to_le_bytes());
        out[4..8].copy_from_slice(&self.y.to_le_bytes());
        out[8..12].copy_from_slice(&self.z.to_le_bytes());
        out[12..16].copy_from_slice(&self.width.to_le_bytes());
        out[16..20].copy_from_slice(&self.height.to_le_bytes());
        out[20..24].copy_from_slice(&self.depth.to_le_bytes());
        out[24..28].copy_from_slice(&self.mipmap_level.to_le_bytes());
        out[28..32].copy_from_slice(&self.slice.to_le_bytes());
        out[32..40].copy_from_slice(&self.bytes_per_row.to_le_bytes());
        out[40..48].copy_from_slice(&self.bytes_per_image.to_le_bytes());
        out[48..56].copy_from_slice(&self.data_len.to_le_bytes());
        out[56..60].copy_from_slice(&self.flags.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            x: read_u32_le(b, 0)?,
            y: read_u32_le(b, 4)?,
            z: read_u32_le(b, 8)?,
            width: read_u32_le(b, 12)?,
            height: read_u32_le(b, 16)?,
            depth: read_u32_le(b, 20)?,
            mipmap_level: read_u32_le(b, 24)?,
            slice: read_u32_le(b, 28)?,
            bytes_per_row: read_u64_le(b, 32)?,
            bytes_per_image: read_u64_le(b, 40)?,
            data_len: read_u64_le(b, 48)?,
            flags: read_u32_le(b, 56)?,
        })
    }
}

/// Payload for `KMTL_OP_CREATE_SAMPLER` (64 bytes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KmtlSamplerDesc {
    pub min_filter: u32,
    pub mag_filter: u32,
    pub mip_filter: u32,
    pub max_anisotropy: u32,
    pub s_address_mode: u32,
    pub t_address_mode: u32,
    pub r_address_mode: u32,
    pub border_color: u32,
    pub normalized_coordinates: u32,
    pub compare_function: u32,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub lod_average: u32,
    pub support_argument_buffers: u32,
}

impl KmtlSamplerDesc {
    pub const WIRE_LEN: usize = 64;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..4].copy_from_slice(&self.min_filter.to_le_bytes());
        out[4..8].copy_from_slice(&self.mag_filter.to_le_bytes());
        out[8..12].copy_from_slice(&self.mip_filter.to_le_bytes());
        out[12..16].copy_from_slice(&self.max_anisotropy.to_le_bytes());
        out[16..20].copy_from_slice(&self.s_address_mode.to_le_bytes());
        out[20..24].copy_from_slice(&self.t_address_mode.to_le_bytes());
        out[24..28].copy_from_slice(&self.r_address_mode.to_le_bytes());
        out[28..32].copy_from_slice(&self.border_color.to_le_bytes());
        out[32..36].copy_from_slice(&self.normalized_coordinates.to_le_bytes());
        out[36..40].copy_from_slice(&self.compare_function.to_le_bytes());
        out[40..44].copy_from_slice(&self.lod_min_clamp.to_bits().to_le_bytes());
        out[44..48].copy_from_slice(&self.lod_max_clamp.to_bits().to_le_bytes());
        out[48..52].copy_from_slice(&self.lod_average.to_le_bytes());
        out[52..56].copy_from_slice(&self.support_argument_buffers.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            min_filter: read_u32_le(b, 0)?,
            mag_filter: read_u32_le(b, 4)?,
            mip_filter: read_u32_le(b, 8)?,
            max_anisotropy: read_u32_le(b, 12)?,
            s_address_mode: read_u32_le(b, 16)?,
            t_address_mode: read_u32_le(b, 20)?,
            r_address_mode: read_u32_le(b, 24)?,
            border_color: read_u32_le(b, 28)?,
            normalized_coordinates: read_u32_le(b, 32)?,
            compare_function: read_u32_le(b, 36)?,
            lod_min_clamp: read_f32_le(b, 40)?,
            lod_max_clamp: read_f32_le(b, 44)?,
            lod_average: read_u32_le(b, 48)?,
            support_argument_buffers: read_u32_le(b, 52)?,
        })
    }
}

/// Embedded stencil descriptor inside `KmtlDepthStencilDesc` (24 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KmtlStencilDesc {
    pub stencil_compare_function: u32,
    pub stencil_failure_operation: u32,
    pub depth_failure_operation: u32,
    pub depth_stencil_pass_operation: u32,
    pub read_mask: u32,
    pub write_mask: u32,
}

impl KmtlStencilDesc {
    pub const WIRE_LEN: usize = 24;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..4].copy_from_slice(&self.stencil_compare_function.to_le_bytes());
        out[4..8].copy_from_slice(&self.stencil_failure_operation.to_le_bytes());
        out[8..12].copy_from_slice(&self.depth_failure_operation.to_le_bytes());
        out[12..16].copy_from_slice(&self.depth_stencil_pass_operation.to_le_bytes());
        out[16..20].copy_from_slice(&self.read_mask.to_le_bytes());
        out[20..24].copy_from_slice(&self.write_mask.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            stencil_compare_function: read_u32_le(b, 0)?,
            stencil_failure_operation: read_u32_le(b, 4)?,
            depth_failure_operation: read_u32_le(b, 8)?,
            depth_stencil_pass_operation: read_u32_le(b, 12)?,
            read_mask: read_u32_le(b, 16)?,
            write_mask: read_u32_le(b, 20)?,
        })
    }
}

/// Payload for `KMTL_OP_CREATE_DEPTH_STENCIL` (64 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KmtlDepthStencilDesc {
    pub depth_compare_function: u32,
    pub depth_write_enabled: u32,
    pub has_front_stencil: u32,
    pub has_back_stencil: u32,
    pub front_stencil: KmtlStencilDesc,
    pub back_stencil: KmtlStencilDesc,
}

impl KmtlDepthStencilDesc {
    pub const WIRE_LEN: usize = 64;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..4].copy_from_slice(&self.depth_compare_function.to_le_bytes());
        out[4..8].copy_from_slice(&self.depth_write_enabled.to_le_bytes());
        out[8..12].copy_from_slice(&self.has_front_stencil.to_le_bytes());
        out[12..16].copy_from_slice(&self.has_back_stencil.to_le_bytes());
        out[16..40].copy_from_slice(&self.front_stencil.encode());
        out[40..64].copy_from_slice(&self.back_stencil.encode());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            depth_compare_function: read_u32_le(b, 0)?,
            depth_write_enabled: read_u32_le(b, 4)?,
            has_front_stencil: read_u32_le(b, 8)?,
            has_back_stencil: read_u32_le(b, 12)?,
            front_stencil: KmtlStencilDesc::decode(&b[16..40])?,
            back_stencil: KmtlStencilDesc::decode(&b[40..64])?,
        })
    }
}

/// Per-color-attachment descriptor inside `KmtlRenderPipelineDesc` (16 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KmtlRenderColorAttachDesc {
    pub pixel_format: u32,
    pub write_mask: u32,
    pub blending_enabled: u8,
    pub rgb_blend_op: u8,
    pub alpha_blend_op: u8,
    pub src_rgb_blend: u8,
    pub dst_rgb_blend: u8,
    pub src_alpha_blend: u8,
    pub dst_alpha_blend: u8,
}

impl KmtlRenderColorAttachDesc {
    pub const WIRE_LEN: usize = 16;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..4].copy_from_slice(&self.pixel_format.to_le_bytes());
        out[4..8].copy_from_slice(&self.write_mask.to_le_bytes());
        out[8] = self.blending_enabled;
        out[9] = self.rgb_blend_op;
        out[10] = self.alpha_blend_op;
        out[11] = self.src_rgb_blend;
        out[12] = self.dst_rgb_blend;
        out[13] = self.src_alpha_blend;
        out[14] = self.dst_alpha_blend;
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            pixel_format: read_u32_le(b, 0)?,
            write_mask: read_u32_le(b, 4)?,
            blending_enabled: b[8],
            rgb_blend_op: b[9],
            alpha_blend_op: b[10],
            src_rgb_blend: b[11],
            dst_rgb_blend: b[12],
            src_alpha_blend: b[13],
            dst_alpha_blend: b[14],
        })
    }
}

/// Vertex attribute descriptor trailing `KmtlRenderPipelineDesc` (16 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KmtlVertexAttrDesc {
    pub attr_index: u32,
    pub format: u32,
    pub offset: u32,
    pub buffer_index: u32,
}

impl KmtlVertexAttrDesc {
    pub const WIRE_LEN: usize = 16;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..4].copy_from_slice(&self.attr_index.to_le_bytes());
        out[4..8].copy_from_slice(&self.format.to_le_bytes());
        out[8..12].copy_from_slice(&self.offset.to_le_bytes());
        out[12..16].copy_from_slice(&self.buffer_index.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            attr_index: read_u32_le(b, 0)?,
            format: read_u32_le(b, 4)?,
            offset: read_u32_le(b, 8)?,
            buffer_index: read_u32_le(b, 12)?,
        })
    }
}

/// Vertex buffer layout descriptor trailing `KmtlRenderPipelineDesc` (16 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KmtlVertexLayoutDesc {
    pub layout_index: u32,
    pub stride: u32,
    pub step_function: u32,
    pub step_rate: u32,
}

impl KmtlVertexLayoutDesc {
    pub const WIRE_LEN: usize = 16;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..4].copy_from_slice(&self.layout_index.to_le_bytes());
        out[4..8].copy_from_slice(&self.stride.to_le_bytes());
        out[8..12].copy_from_slice(&self.step_function.to_le_bytes());
        out[12..16].copy_from_slice(&self.step_rate.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            layout_index: read_u32_le(b, 0)?,
            stride: read_u32_le(b, 4)?,
            step_function: read_u32_le(b, 8)?,
            step_rate: read_u32_le(b, 12)?,
        })
    }
}

/// Decoded payload for `KMTL_OP_CREATE_RENDER_PIPELINE` (192B header + attrs + layouts + label).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KmtlRenderPipelineDesc {
    pub vertex_fn_handle: u64,
    pub fragment_fn_handle: u64,
    pub raster_sample_count: u32,
    pub depth_pixel_format: u32,
    pub stencil_pixel_format: u32,
    pub input_primitive_topology: u32,
    pub flags: u32,
    pub color_attachments: [KmtlRenderColorAttachDesc; KMTL_MAX_COLOR_ATTACHMENTS],
    pub vertex_attrs: Vec<KmtlVertexAttrDesc>,
    pub vertex_layouts: Vec<KmtlVertexLayoutDesc>,
    pub label: String,
}

impl KmtlRenderPipelineDesc {
    pub const HDR_WIRE_LEN: usize = 192;

    pub fn encode(&self) -> Vec<u8> {
        let label_bytes = self.label.as_bytes();
        let total = Self::HDR_WIRE_LEN
            + self.vertex_attrs.len() * KmtlVertexAttrDesc::WIRE_LEN
            + self.vertex_layouts.len() * KmtlVertexLayoutDesc::WIRE_LEN
            + label_bytes.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&self.vertex_fn_handle.to_le_bytes());
        out.extend_from_slice(&self.fragment_fn_handle.to_le_bytes());
        out.extend_from_slice(&self.raster_sample_count.to_le_bytes());
        out.extend_from_slice(&self.depth_pixel_format.to_le_bytes());
        out.extend_from_slice(&self.stencil_pixel_format.to_le_bytes());
        out.extend_from_slice(&self.input_primitive_topology.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&(self.vertex_attrs.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.vertex_layouts.len() as u32).to_le_bytes());
        out.extend_from_slice(&(label_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&[0u8; 16]);
        for ca in &self.color_attachments {
            out.extend_from_slice(&ca.encode());
        }
        for va in &self.vertex_attrs {
            out.extend_from_slice(&va.encode());
        }
        for vl in &self.vertex_layouts {
            out.extend_from_slice(&vl.encode());
        }
        out.extend_from_slice(label_bytes);
        out
    }

    pub fn decode(b: &[u8]) -> Result<Self, &'static str> {
        if b.len() < Self::HDR_WIRE_LEN || b.len() > 65536 {
            return Err("invalid render pipeline descriptor size");
        }
        let vertex_fn_handle = read_u64_le(b, 0).ok_or("bad rpso")?;
        let fragment_fn_handle = read_u64_le(b, 8).ok_or("bad rpso")?;
        let raster_sample_count = read_u32_le(b, 16).ok_or("bad rpso")?;
        let depth_pixel_format = read_u32_le(b, 20).ok_or("bad rpso")?;
        let stencil_pixel_format = read_u32_le(b, 24).ok_or("bad rpso")?;
        let input_primitive_topology = read_u32_le(b, 28).ok_or("bad rpso")?;
        let flags = read_u32_le(b, 32).ok_or("bad rpso")?;
        let num_attrs = read_u32_le(b, 36).ok_or("bad rpso")?;
        let num_layouts = read_u32_le(b, 40).ok_or("bad rpso")?;
        let label_len = read_u32_le(b, 44).ok_or("bad rpso")?;
        if num_attrs > KMTL_MAX_VERTEX_ATTRS
            || num_layouts > KMTL_MAX_VERTEX_LAYOUTS
            || label_len > 1024
            || input_primitive_topology > 3
        {
            return Err("invalid render pipeline descriptor counts");
        }
        let need = Self::HDR_WIRE_LEN
            + (num_attrs as usize) * KmtlVertexAttrDesc::WIRE_LEN
            + (num_layouts as usize) * KmtlVertexLayoutDesc::WIRE_LEN
            + (label_len as usize);
        if need > b.len() {
            return Err("truncated render pipeline descriptor");
        }
        let mut color_attachments = [KmtlRenderColorAttachDesc::default(); KMTL_MAX_COLOR_ATTACHMENTS];
        for (i, ca) in color_attachments.iter_mut().enumerate() {
            let off = 64 + i * KmtlRenderColorAttachDesc::WIRE_LEN;
            *ca = KmtlRenderColorAttachDesc::decode(&b[off..off + 16]).ok_or("bad color attach")?;
            if ca.pixel_format == 0 && ca.blending_enabled == 0 && ca.write_mask == 0 {
                continue;
            }
            if ca.rgb_blend_op > 4
                || ca.alpha_blend_op > 4
                || ca.src_rgb_blend > 18
                || ca.dst_rgb_blend > 18
                || ca.src_alpha_blend > 18
                || ca.dst_alpha_blend > 18
            {
                return Err("invalid color attachment blend settings");
            }
        }
        let mut pos = Self::HDR_WIRE_LEN;
        let mut vertex_attrs = Vec::with_capacity(num_attrs as usize);
        for _ in 0..num_attrs {
            let va = KmtlVertexAttrDesc::decode(&b[pos..pos + 16]).ok_or("bad vertex attr")?;
            pos += 16;
            if va.attr_index >= KMTL_MAX_VERTEX_ATTRS || va.buffer_index >= 31 {
                return Err("vertex attribute index out of range");
            }
            vertex_attrs.push(va);
        }
        let mut vertex_layouts = Vec::with_capacity(num_layouts as usize);
        for _ in 0..num_layouts {
            let vl = KmtlVertexLayoutDesc::decode(&b[pos..pos + 16]).ok_or("bad vertex layout")?;
            pos += 16;
            if vl.layout_index >= KMTL_MAX_VERTEX_LAYOUTS || vl.step_function > 4 {
                return Err("vertex layout index or stepFunction invalid");
            }
            vertex_layouts.push(vl);
        }
        let label = if label_len > 0 {
            String::from_utf8_lossy(&b[pos..pos + label_len as usize]).into_owned()
        } else {
            String::new()
        };
        Ok(Self {
            vertex_fn_handle,
            fragment_fn_handle,
            raster_sample_count,
            depth_pixel_format,
            stencil_pixel_format,
            input_primitive_topology,
            flags,
            color_attachments,
            vertex_attrs,
            vertex_layouts,
            label,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KmtlViewportData {
    pub origin_x: f64,
    pub origin_y: f64,
    pub width: f64,
    pub height: f64,
    pub znear: f64,
    pub zfar: f64,
}

impl KmtlViewportData {
    pub const WIRE_LEN: usize = 48;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..8].copy_from_slice(&self.origin_x.to_bits().to_le_bytes());
        out[8..16].copy_from_slice(&self.origin_y.to_bits().to_le_bytes());
        out[16..24].copy_from_slice(&self.width.to_bits().to_le_bytes());
        out[24..32].copy_from_slice(&self.height.to_bits().to_le_bytes());
        out[32..40].copy_from_slice(&self.znear.to_bits().to_le_bytes());
        out[40..48].copy_from_slice(&self.zfar.to_bits().to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            origin_x: read_f64_le(b, 0)?,
            origin_y: read_f64_le(b, 8)?,
            width: read_f64_le(b, 16)?,
            height: read_f64_le(b, 24)?,
            znear: read_f64_le(b, 32)?,
            zfar: read_f64_le(b, 40)?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KmtlScissorData {
    pub x: u64,
    pub y: u64,
    pub width: u64,
    pub height: u64,
}

impl KmtlScissorData {
    pub const WIRE_LEN: usize = 32;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..8].copy_from_slice(&self.x.to_le_bytes());
        out[8..16].copy_from_slice(&self.y.to_le_bytes());
        out[16..24].copy_from_slice(&self.width.to_le_bytes());
        out[24..32].copy_from_slice(&self.height.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            x: read_u64_le(b, 0)?,
            y: read_u64_le(b, 8)?,
            width: read_u64_le(b, 16)?,
            height: read_u64_le(b, 24)?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct KmtlRpColorAttach {
    pub tex_handle: u64,
    pub resolve_tex_handle: u64,
    pub level: u32,
    pub slice: u32,
    pub depth_plane: u32,
    pub resolve_level: u32,
    pub resolve_slice: u32,
    pub resolve_depth_plane: u32,
    pub load_action: u16,
    pub store_action: u16,
    pub store_action_options: u32,
    pub clear_r: f64,
    pub clear_g: f64,
    pub clear_b: f64,
    pub clear_a: f64,
}

impl KmtlRpColorAttach {
    pub const WIRE_LEN: usize = 80;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..8].copy_from_slice(&self.tex_handle.to_le_bytes());
        out[8..16].copy_from_slice(&self.resolve_tex_handle.to_le_bytes());
        out[16..20].copy_from_slice(&self.level.to_le_bytes());
        out[20..24].copy_from_slice(&self.slice.to_le_bytes());
        out[24..28].copy_from_slice(&self.depth_plane.to_le_bytes());
        out[28..32].copy_from_slice(&self.resolve_level.to_le_bytes());
        out[32..36].copy_from_slice(&self.resolve_slice.to_le_bytes());
        out[36..40].copy_from_slice(&self.resolve_depth_plane.to_le_bytes());
        out[40..42].copy_from_slice(&self.load_action.to_le_bytes());
        out[42..44].copy_from_slice(&self.store_action.to_le_bytes());
        out[44..48].copy_from_slice(&self.store_action_options.to_le_bytes());
        out[48..56].copy_from_slice(&self.clear_r.to_bits().to_le_bytes());
        out[56..64].copy_from_slice(&self.clear_g.to_bits().to_le_bytes());
        out[64..72].copy_from_slice(&self.clear_b.to_bits().to_le_bytes());
        out[72..80].copy_from_slice(&self.clear_a.to_bits().to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            tex_handle: read_u64_le(b, 0)?,
            resolve_tex_handle: read_u64_le(b, 8)?,
            level: read_u32_le(b, 16)?,
            slice: read_u32_le(b, 20)?,
            depth_plane: read_u32_le(b, 24)?,
            resolve_level: read_u32_le(b, 28)?,
            resolve_slice: read_u32_le(b, 32)?,
            resolve_depth_plane: read_u32_le(b, 36)?,
            load_action: read_u16_le(b, 40)?,
            store_action: read_u16_le(b, 42)?,
            store_action_options: read_u32_le(b, 44)?,
            clear_r: read_f64_le(b, 48)?,
            clear_g: read_f64_le(b, 56)?,
            clear_b: read_f64_le(b, 64)?,
            clear_a: read_f64_le(b, 72)?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct KmtlRpDepthAttach {
    pub tex_handle: u64,
    pub resolve_tex_handle: u64,
    pub level: u32,
    pub slice: u32,
    pub depth_plane: u32,
    pub resolve_level: u32,
    pub resolve_slice: u32,
    pub resolve_depth_plane: u32,
    pub load_action: u16,
    pub store_action: u16,
    pub resolve_filter: u32,
    pub clear_depth: f64,
}

impl KmtlRpDepthAttach {
    pub const WIRE_LEN: usize = 56;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..8].copy_from_slice(&self.tex_handle.to_le_bytes());
        out[8..16].copy_from_slice(&self.resolve_tex_handle.to_le_bytes());
        out[16..20].copy_from_slice(&self.level.to_le_bytes());
        out[20..24].copy_from_slice(&self.slice.to_le_bytes());
        out[24..28].copy_from_slice(&self.depth_plane.to_le_bytes());
        out[28..32].copy_from_slice(&self.resolve_level.to_le_bytes());
        out[32..36].copy_from_slice(&self.resolve_slice.to_le_bytes());
        out[36..40].copy_from_slice(&self.resolve_depth_plane.to_le_bytes());
        out[40..42].copy_from_slice(&self.load_action.to_le_bytes());
        out[42..44].copy_from_slice(&self.store_action.to_le_bytes());
        out[44..48].copy_from_slice(&self.resolve_filter.to_le_bytes());
        out[48..56].copy_from_slice(&self.clear_depth.to_bits().to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            tex_handle: read_u64_le(b, 0)?,
            resolve_tex_handle: read_u64_le(b, 8)?,
            level: read_u32_le(b, 16)?,
            slice: read_u32_le(b, 20)?,
            depth_plane: read_u32_le(b, 24)?,
            resolve_level: read_u32_le(b, 28)?,
            resolve_slice: read_u32_le(b, 32)?,
            resolve_depth_plane: read_u32_le(b, 36)?,
            load_action: read_u16_le(b, 40)?,
            store_action: read_u16_le(b, 42)?,
            resolve_filter: read_u32_le(b, 44)?,
            clear_depth: read_f64_le(b, 48)?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KmtlRpStencilAttach {
    pub tex_handle: u64,
    pub resolve_tex_handle: u64,
    pub level: u32,
    pub slice: u32,
    pub depth_plane: u32,
    pub resolve_level: u32,
    pub resolve_slice: u32,
    pub resolve_depth_plane: u32,
    pub load_action: u16,
    pub store_action: u16,
    pub resolve_filter: u32,
    pub clear_stencil: u32,
}

impl KmtlRpStencilAttach {
    pub const WIRE_LEN: usize = 56;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..8].copy_from_slice(&self.tex_handle.to_le_bytes());
        out[8..16].copy_from_slice(&self.resolve_tex_handle.to_le_bytes());
        out[16..20].copy_from_slice(&self.level.to_le_bytes());
        out[20..24].copy_from_slice(&self.slice.to_le_bytes());
        out[24..28].copy_from_slice(&self.depth_plane.to_le_bytes());
        out[28..32].copy_from_slice(&self.resolve_level.to_le_bytes());
        out[32..36].copy_from_slice(&self.resolve_slice.to_le_bytes());
        out[36..40].copy_from_slice(&self.resolve_depth_plane.to_le_bytes());
        out[40..42].copy_from_slice(&self.load_action.to_le_bytes());
        out[42..44].copy_from_slice(&self.store_action.to_le_bytes());
        out[44..48].copy_from_slice(&self.resolve_filter.to_le_bytes());
        out[48..52].copy_from_slice(&self.clear_stencil.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            tex_handle: read_u64_le(b, 0)?,
            resolve_tex_handle: read_u64_le(b, 8)?,
            level: read_u32_le(b, 16)?,
            slice: read_u32_le(b, 20)?,
            depth_plane: read_u32_le(b, 24)?,
            resolve_level: read_u32_le(b, 28)?,
            resolve_slice: read_u32_le(b, 32)?,
            resolve_depth_plane: read_u32_le(b, 36)?,
            load_action: read_u16_le(b, 40)?,
            store_action: read_u16_le(b, 42)?,
            resolve_filter: read_u32_le(b, 44)?,
            clear_stencil: read_u32_le(b, 48)?,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct KmtlBeginRenderPass {
    pub flags: u32,
    pub rt_width: u32,
    pub rt_height: u32,
    pub rt_array_length: u32,
    pub default_sample_count: u32,
    pub depth: KmtlRpDepthAttach,
    pub stencil: KmtlRpStencilAttach,
    pub colors: Vec<KmtlRpColorAttach>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KmtlBlitBufTex {
    pub buf_handle: u64,
    pub buf_offset: u64,
    pub bytes_per_row: u64,
    pub bytes_per_image: u64,
    pub tex_handle: u64,
    pub slice: u32,
    pub level: u32,
    pub ox: u32,
    pub oy: u32,
    pub oz: u32,
    pub w: u32,
    pub h: u32,
    pub d: u32,
    pub options: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KmtlBlitTexTex {
    pub src_handle: u64,
    pub dst_handle: u64,
    pub src_slice: u32,
    pub src_level: u32,
    pub src_x: u32,
    pub src_y: u32,
    pub src_z: u32,
    pub w: u32,
    pub h: u32,
    pub d: u32,
    pub dst_slice: u32,
    pub dst_level: u32,
    pub dst_x: u32,
    pub dst_y: u32,
    pub dst_z: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureInfo {
    pub allocated_size: u64,
    pub mipmap_level_count: u32,
    pub sample_count: u32,
}

/// Validate a `KmtlTextureDesc` header for non-view or view creation.
pub fn validate_texture_desc(td: &KmtlTextureDesc) -> Result<(), &'static str> {
    if td.texture_type > 9 {
        return Err("invalid texture_type");
    }
    if (td.flags & KMTL_TEX_DESC_FLAG_VIEW) != 0 {
        if td.parent_handle == 0 || td.level_count == 0 || td.slice_count == 0 {
            return Err("invalid texture view parameters");
        }
        return Ok(());
    }
    if td.pixel_format == 0
        || td.width == 0
        || td.width > 16384
        || td.height == 0
        || td.height > 16384
        || td.depth == 0
        || td.depth > 2048
        || td.array_length == 0
        || td.array_length > 2048
        || td.mipmap_level_count == 0
        || td.mipmap_level_count > 16
        || td.sample_count == 0
        || td.sample_count > 16
        || td.storage_mode > 3
    {
        return Err("invalid texture dimensions or format");
    }
    Ok(())
}

/// Validate a `KmtlSamplerDesc`.
pub fn validate_sampler_desc(sd: &KmtlSamplerDesc) -> Result<(), &'static str> {
    if sd.min_filter > 1
        || sd.mag_filter > 1
        || sd.mip_filter > 2
        || sd.s_address_mode > 5
        || sd.t_address_mode > 5
        || sd.r_address_mode > 5
        || sd.border_color > 2
        || sd.compare_function > 7
        || sd.max_anisotropy == 0
        || sd.max_anisotropy > 16
    {
        return Err("invalid sampler descriptor fields");
    }
    Ok(())
}

/// Validate a `KmtlDepthStencilDesc`.
pub fn validate_depth_stencil_desc(dsd: &KmtlDepthStencilDesc) -> Result<(), &'static str> {
    let valid_stencil = |s: &KmtlStencilDesc| {
        s.stencil_compare_function <= 7
            && s.stencil_failure_operation <= 7
            && s.depth_failure_operation <= 7
            && s.depth_stencil_pass_operation <= 7
    };
    if dsd.depth_compare_function > 7
        || (dsd.has_front_stencil != 0 && !valid_stencil(&dsd.front_stencil))
        || (dsd.has_back_stencil != 0 && !valid_stencil(&dsd.back_stencil))
    {
        return Err("invalid depth-stencil descriptor fields");
    }
    Ok(())
}

// --- Stage G2 Display Surface & Present Wire Structs (matching kmtl_proto.h) ---

pub const KMTL_MAX_SURFACES_PER_CLIENT: usize = 16;
pub const KMTL_MAX_SWAPCHAIN_DRAWABLES: usize = 4;
pub const KMTL_SURFACE_DEFAULT_DRAWABLES: u32 = 3;
pub const KMTL_SURFACE_MAX_DIM: u32 = 16384;

pub const KMTL_SURFACE_FLAG_FRAMEBUFFER_ONLY: u32 = 1 << 0;
pub const KMTL_SURFACE_FLAG_DISPLAY_SYNC: u32 = 1 << 1;
pub const KMTL_SURFACE_FLAG_QUERY_ONLY: u32 = 1 << 2;
pub const KMTL_SURFACE_FLAG_ALLOW_TIMEOUT: u32 = 1 << 3;

pub const KMTL_SURFACE_STATE_CLOSED: u32 = 1 << 0;
pub const KMTL_SURFACE_STATE_RESIZED: u32 = 1 << 1;
pub const KMTL_SURFACE_STATE_HIDDEN: u32 = 1 << 2;

pub const KMTL_PRESENT_FLAG_AT_TIME: u32 = 1 << 0;
pub const KMTL_PRESENT_FLAG_AFTER_MIN_DUR: u32 = 1 << 1;
pub const KMTL_PRESENT_FLAG_DISCARD: u32 = 1 << 2;

/// Payload for `KMTL_OP_CREATE_SURFACE` and `KMTL_OP_CONFIGURE_SURFACE` (32 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KmtlSurfaceDesc {
    pub width: u32,
    pub height: u32,
    pub pixel_format: u32,
    pub drawable_count: u32,
    pub flags: u32,
}

impl KmtlSurfaceDesc {
    pub const WIRE_LEN: usize = 32;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..4].copy_from_slice(&self.width.to_le_bytes());
        out[4..8].copy_from_slice(&self.height.to_le_bytes());
        out[8..12].copy_from_slice(&self.pixel_format.to_le_bytes());
        out[12..16].copy_from_slice(&self.drawable_count.to_le_bytes());
        out[16..20].copy_from_slice(&self.flags.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            width: read_u32_le(b, 0)?,
            height: read_u32_le(b, 4)?,
            pixel_format: read_u32_le(b, 8)?,
            drawable_count: read_u32_le(b, 12)?,
            flags: read_u32_le(b, 16)?,
        })
    }
}

/// Returned as extra payload for `KMTL_OP_CREATE_SURFACE` and `KMTL_OP_CONFIGURE_SURFACE` (32 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KmtlSurfaceInfo {
    pub width: u32,
    pub height: u32,
    pub window_width: u32,
    pub window_height: u32,
    pub scale_milli: u32,
    pub pixel_format: u32,
    pub drawable_count: u32,
    pub state_flags: u32,
}

impl KmtlSurfaceInfo {
    pub const WIRE_LEN: usize = 32;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..4].copy_from_slice(&self.width.to_le_bytes());
        out[4..8].copy_from_slice(&self.height.to_le_bytes());
        out[8..12].copy_from_slice(&self.window_width.to_le_bytes());
        out[12..16].copy_from_slice(&self.window_height.to_le_bytes());
        out[16..20].copy_from_slice(&self.scale_milli.to_le_bytes());
        out[20..24].copy_from_slice(&self.pixel_format.to_le_bytes());
        out[24..28].copy_from_slice(&self.drawable_count.to_le_bytes());
        out[28..32].copy_from_slice(&self.state_flags.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            width: read_u32_le(b, 0)?,
            height: read_u32_le(b, 4)?,
            window_width: read_u32_le(b, 8)?,
            window_height: read_u32_le(b, 12)?,
            scale_milli: read_u32_le(b, 16)?,
            pixel_format: read_u32_le(b, 20)?,
            drawable_count: read_u32_le(b, 24)?,
            state_flags: read_u32_le(b, 28)?,
        })
    }
}

/// Returned as extra payload for `KMTL_OP_ACQUIRE_DRAWABLE` (32 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KmtlDrawableInfo {
    pub drawable_id: u64,
    pub texture_handle: u64,
    pub width: u32,
    pub height: u32,
    pub pixel_format: u32,
    pub state_flags: u32,
}

impl KmtlDrawableInfo {
    pub const WIRE_LEN: usize = 32;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..8].copy_from_slice(&self.drawable_id.to_le_bytes());
        out[8..16].copy_from_slice(&self.texture_handle.to_le_bytes());
        out[16..20].copy_from_slice(&self.width.to_le_bytes());
        out[20..24].copy_from_slice(&self.height.to_le_bytes());
        out[24..28].copy_from_slice(&self.pixel_format.to_le_bytes());
        out[28..32].copy_from_slice(&self.state_flags.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            drawable_id: read_u64_le(b, 0)?,
            texture_handle: read_u64_le(b, 8)?,
            width: read_u32_le(b, 16)?,
            height: read_u32_le(b, 20)?,
            pixel_format: read_u32_le(b, 24)?,
            state_flags: read_u32_le(b, 28)?,
        })
    }
}

/// Payload for standalone `KMTL_OP_PRESENT_DRAWABLE` (32 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KmtlPresentReq {
    pub drawable_id: u64,
    pub flags: u32,
    pub target_time_ns: u64,
    pub min_duration_ns: u64,
}

impl KmtlPresentReq {
    pub const WIRE_LEN: usize = 32;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..8].copy_from_slice(&self.drawable_id.to_le_bytes());
        out[8..12].copy_from_slice(&self.flags.to_le_bytes());
        out[16..24].copy_from_slice(&self.target_time_ns.to_le_bytes());
        out[24..32].copy_from_slice(&self.min_duration_ns.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            drawable_id: read_u64_le(b, 0)?,
            flags: read_u32_le(b, 8)?,
            target_time_ns: read_u64_le(b, 16)?,
            min_duration_ns: read_u64_le(b, 24)?,
        })
    }
}

/// Command payload for `KMTL_CMD_PRESENT_DRAWABLE = 80` (48-byte command record).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KmtlCmdPresentDrawable {
    pub surface_handle: u64,
    pub drawable_id: u64,
    pub flags: u32,
    pub target_time_ns: u64,
    pub min_duration_ns: u64,
}

/// Supported CAMetalLayer / display surface `MTLPixelFormat` raw values.
pub fn is_valid_surface_pixel_format(pf: u32) -> bool {
    matches!(pf, 70 | 71 | 80 | 81 | 90 | 94 | 115)
}

/// Clamp requested swapchain drawable count to `[2, KMTL_MAX_SWAPCHAIN_DRAWABLES]` (0 -> 3).
pub fn clamp_surface_drawable_count(requested: u32) -> u32 {
    if requested == 0 {
        KMTL_SURFACE_DEFAULT_DRAWABLES
    } else if requested < 2 {
        2
    } else if requested as usize > KMTL_MAX_SWAPCHAIN_DRAWABLES {
        KMTL_MAX_SWAPCHAIN_DRAWABLES as u32
    } else {
        requested
    }
}
