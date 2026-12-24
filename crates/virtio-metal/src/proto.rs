//! Wire protocol definitions matching kido `kmtl_proto.h`.

pub const KMTL_VIRTIO_DEVICE_ID: u16 = 0x0050;
pub const KMTL_PCI_VENDOR_ID: u16 = 0x1af4;
pub const KMTL_PCI_DEVICE_ID: u16 = 0x1040 + KMTL_VIRTIO_DEVICE_ID; // 0x1090
pub const KMTL_PCI_CLASS_CODE: u32 = 0x030200; // 3D controller (class 0x03, subclass 0x02)
pub const DEFAULT_METAL_PCI_SLOT: u8 = 3;
pub const DEFAULT_METAL_SHM_MIB: usize = 64;

pub const KMTL_MAGIC: u32 = 0x4B4D_544C; // "KMTL"
pub const KMTL_PROTO_VERSION: u32 = 1;
pub const KMTL_SHM_REGION_ID: u8 = 0;

pub const KMTL_REQ_HDR_LEN: usize = 40;
pub const KMTL_RESP_HDR_LEN: usize = 32;
pub const KMTL_DEV_CFG_LEN: usize = 64;
pub const KMTL_DEV_INFO_LEN: usize = 256;

pub const KMTL_MAX_IN_PAYLOAD: usize = 32 * 1024 * 1024;
pub const KMTL_MAX_CMD_PAYLOAD: usize = 16 * 1024 * 1024;
pub const KMTL_MAX_CMDS_PER_COMMIT: usize = 8192;
pub const KMTL_MAX_DISPATCHES_PER_COMMIT: usize = 1024;
pub const KMTL_MAX_SET_BYTES_PER_COMMIT: usize = 256 * 1024;
pub const KMTL_MAX_OUT_PAYLOAD: usize = 8 * 1024 * 1024;
pub const KMTL_MAX_SET_BYTES: u32 = 4096;
pub const KMTL_MAX_BUFFER_SLOTS: u32 = 31;
pub const KMTL_MAX_LIB_SOURCE_BYTES: usize = 4 * 1024 * 1024;
pub const KMTL_MAX_LIB_BINARY_BYTES: usize = 32 * 1024 * 1024;
pub const KMTL_MAX_MACROS: u32 = 1024;
pub const KMTL_MAX_FUNC_CONSTANTS: u32 = 256;
pub const KMTL_MAX_CLIENTS: usize = 256;

pub const KMTL_MAX_BUFFERS_PER_CLIENT: usize = 4096;
pub const KMTL_MAX_LIBS_PER_CLIENT: usize = 256;
pub const KMTL_MAX_FNS_PER_CLIENT: usize = 2048;
pub const KMTL_MAX_PSOS_PER_CLIENT: usize = 2048;
pub const KMTL_MAX_QUEUES_PER_CLIENT: usize = 64;

pub const KMTL_FEAT_UNIFIED_MEMORY: u32 = 1 << 0;
pub const KMTL_FEAT_NATIVE_METALLIB: u32 = 1 << 1;
pub const KMTL_FEAT_BFLOAT16: u32 = 1 << 2;
pub const KMTL_FEAT_SIMDGROUP_MATRIX: u32 = 1 << 3;
pub const KMTL_FEAT_DMA_COHERENT: u32 = 1 << 4;
pub const KMTL_FEAT_MULTI_DEVICE: u32 = 1 << 5;
pub const KMTL_FEAT_GRAPHICS: u32 = 1 << 6;
pub const KMTL_FEAT_COMPLETION_PAGE: u32 = 1 << 7;
pub const KMTL_FEAT_DISPLAY: u32 = 1 << 8;
pub const KMTL_FEAT_INPUT: u32 = 1 << 10;

pub const KMTL_MAX_INPUT_BATCH: u32 = 256;
pub const KMTL_INPUT_EVENT_WIRE_LEN: usize = 32;
pub const KMTL_INPUT_CAPS_WIRE_LEN: usize = 24;
pub const KMTL_INPUT_POLL_RESP_WIRE_LEN: usize = 48;

pub const KMTL_INPUT_TIER_RAW_HID: u32 = 0;
pub const KMTL_INPUT_TIER_OS_SUBFRAME: u32 = 1;
pub const KMTL_INPUT_TIER_WEB_COALESCED: u32 = 2;
pub const KMTL_INPUT_TIER_FRAME_SYNC: u32 = 3;

pub const KMTL_IN_EV_NONE: u16 = 0;
pub const KMTL_IN_EV_KEY_DOWN: u16 = 1;
pub const KMTL_IN_EV_KEY_UP: u16 = 2;
pub const KMTL_IN_EV_MODIFIERS: u16 = 3;
pub const KMTL_IN_EV_PTR_MOVE: u16 = 4;
pub const KMTL_IN_EV_BTN_DOWN: u16 = 5;
pub const KMTL_IN_EV_BTN_UP: u16 = 6;
pub const KMTL_IN_EV_SCROLL: u16 = 7;
pub const KMTL_IN_EV_MAGNIFY: u16 = 8;
pub const KMTL_IN_EV_TOUCH_DOWN: u16 = 9;
pub const KMTL_IN_EV_TOUCH_MOVE: u16 = 10;
pub const KMTL_IN_EV_TOUCH_UP: u16 = 11;
pub const KMTL_IN_EV_FOCUS: u16 = 12;

pub const KMTL_INPUT_FLAG_RAW: u32 = 1 << 0;
pub const KMTL_INPUT_FLAG_COALESCED: u32 = 1 << 1;
pub const KMTL_INPUT_FLAG_SYNTHETIC: u32 = 1 << 2;
pub const KMTL_INPUT_FLAG_REPEAT: u32 = 1 << 3;
pub const KMTL_INPUT_FLAG_PRECISE: u32 = 1 << 4;

pub const KMTL_INPUT_MOD_SHIFT: u32 = 1 << 16;
pub const KMTL_INPUT_MOD_CTRL: u32 = 1 << 17;
pub const KMTL_INPUT_MOD_ALT: u32 = 1 << 18;
pub const KMTL_INPUT_MOD_META: u32 = 1 << 19;
pub const KMTL_INPUT_MOD_CAPS: u32 = 1 << 20;

pub const KMTL_INPUT_CAP_REL_PTR: u32 = 1 << 0;
pub const KMTL_INPUT_CAP_ABS_PTR: u32 = 1 << 1;
pub const KMTL_INPUT_CAP_SCROLL: u32 = 1 << 2;
pub const KMTL_INPUT_CAP_GESTURE: u32 = 1 << 3;
pub const KMTL_INPUT_CAP_TOUCH: u32 = 1 << 4;

pub const KMTL_COMMIT_WAIT_COMPLETED: u64 = 1 << 0;
pub const KMTL_COMMIT_WAIT_SCHEDULED: u64 = 1 << 1;

pub const KMTL_FAM_APPLE1: u64 = 1 << 0;
pub const KMTL_FAM_APPLE2: u64 = 1 << 1;
pub const KMTL_FAM_APPLE3: u64 = 1 << 2;
pub const KMTL_FAM_APPLE4: u64 = 1 << 3;
pub const KMTL_FAM_APPLE5: u64 = 1 << 4;
pub const KMTL_FAM_APPLE6: u64 = 1 << 5;
pub const KMTL_FAM_APPLE7: u64 = 1 << 6;
pub const KMTL_FAM_APPLE8: u64 = 1 << 7;
pub const KMTL_FAM_APPLE9: u64 = 1 << 8;
pub const KMTL_FAM_APPLE10: u64 = 1 << 9;
pub const KMTL_FAM_COMMON1: u64 = 1 << 16;
pub const KMTL_FAM_COMMON2: u64 = 1 << 17;
pub const KMTL_FAM_COMMON3: u64 = 1 << 18;
pub const KMTL_FAM_MAC2: u64 = 1 << 20;
pub const KMTL_FAM_METAL3: u64 = 1 << 24;
pub const KMTL_FAM_METAL4: u64 = 1 << 25;

use crate::graphics_proto::{
    KmtlBeginRenderPass, KmtlBlitBufTex, KmtlBlitTexTex, KmtlCmdPresentDrawable,
    KmtlRpColorAttach, KmtlRpDepthAttach, KmtlRpStencilAttach, KmtlScissorData, KmtlViewportData,
    KMTL_MAX_COLOR_ATTACHMENTS, KMTL_MAX_SAMPLER_SLOTS, KMTL_MAX_SCISSORS, KMTL_MAX_TEXTURE_SLOTS,
    KMTL_MAX_VIEWPORTS,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum KmtlOpcode {
    GetDeviceInfo = 1,
    ClientOpen = 2,
    ClientClose = 3,
    CreateBuffer = 10,
    DestroyBuffer = 11,
    CreateLibrarySource = 20,
    CreateLibraryData = 21,
    DestroyLibrary = 22,
    CreateFunction = 23,
    DestroyFunction = 24,
    CreateComputePipeline = 25,
    DestroyPipeline = 26,
    CreateQueue = 30,
    DestroyQueue = 31,
    CommitCommandBuffer = 40,
    WaitQueue = 41,
    // Graphics opcodes (gated by KMTL_FEAT_GRAPHICS).
    CreateTexture = 50,
    DestroyTexture = 51,
    TextureReplaceRegion = 52,
    TextureGetBytes = 53,
    CreateSampler = 54,
    DestroySampler = 55,
    CreateDepthStencil = 56,
    DestroyDepthStencil = 57,
    CreateRenderPipeline = 58,
    DestroyRenderPipeline = 59,
    // Display presentation opcodes (gated by KMTL_FEAT_DISPLAY).
    CreateSurface = 60,
    DestroySurface = 61,
    ConfigureSurface = 62,
    AcquireDrawable = 63,
    PresentDrawable = 64,
    // Host->guest event-driven input polling (gated by KMTL_FEAT_INPUT).
    PollInput = 83,
}

impl KmtlOpcode {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::GetDeviceInfo),
            2 => Some(Self::ClientOpen),
            3 => Some(Self::ClientClose),
            10 => Some(Self::CreateBuffer),
            11 => Some(Self::DestroyBuffer),
            20 => Some(Self::CreateLibrarySource),
            21 => Some(Self::CreateLibraryData),
            22 => Some(Self::DestroyLibrary),
            23 => Some(Self::CreateFunction),
            24 => Some(Self::DestroyFunction),
            25 => Some(Self::CreateComputePipeline),
            26 => Some(Self::DestroyPipeline),
            30 => Some(Self::CreateQueue),
            31 => Some(Self::DestroyQueue),
            40 => Some(Self::CommitCommandBuffer),
            41 => Some(Self::WaitQueue),
            50 => Some(Self::CreateTexture),
            51 => Some(Self::DestroyTexture),
            52 => Some(Self::TextureReplaceRegion),
            53 => Some(Self::TextureGetBytes),
            54 => Some(Self::CreateSampler),
            55 => Some(Self::DestroySampler),
            56 => Some(Self::CreateDepthStencil),
            57 => Some(Self::DestroyDepthStencil),
            58 => Some(Self::CreateRenderPipeline),
            59 => Some(Self::DestroyRenderPipeline),
            60 => Some(Self::CreateSurface),
            61 => Some(Self::DestroySurface),
            62 => Some(Self::ConfigureSurface),
            63 => Some(Self::AcquireDrawable),
            64 => Some(Self::PresentDrawable),
            83 => Some(Self::PollInput),
            _ => None,
        }
    }

    pub fn is_graphics(self) -> bool {
        matches!(
            self,
            Self::CreateTexture
                | Self::DestroyTexture
                | Self::TextureReplaceRegion
                | Self::TextureGetBytes
                | Self::CreateSampler
                | Self::DestroySampler
                | Self::CreateDepthStencil
                | Self::DestroyDepthStencil
                | Self::CreateRenderPipeline
                | Self::DestroyRenderPipeline
        )
    }

    pub fn is_display(self) -> bool {
        matches!(
            self,
            Self::CreateSurface
                | Self::DestroySurface
                | Self::ConfigureSurface
                | Self::AcquireDrawable
                | Self::PresentDrawable
        )
    }

    pub fn is_input(self) -> bool {
        matches!(self, Self::PollInput)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum KmtlStatus {
    Ok = 0,
    ErrPerm = -1,
    ErrNoent = -2,
    ErrIo = -5,
    ErrNomem = -12,
    ErrBusy = -16,
    ErrInval = -22,
    ErrNospc = -28,
    ErrUnsupp = -95,
    ErrCompile = -100,
    ErrGpu = -101,
    ErrDevRemoved = -102,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum KmtlCmdOp {
    BeginCompute = 1,
    EndEncoder = 2,
    SetPipeline = 3,
    SetBuffer = 4,
    SetBufferOffset = 5,
    SetBytes = 6,
    SetTgMem = 7,
    DispatchThreadgroups = 8,
    DispatchThreads = 9,
    DispatchIndirect = 10,
    MemoryBarrier = 11,
    SetComputeTexture = 12,
    SetComputeSampler = 13,

    BeginBlit = 20,
    BlitCopyBuffer = 21,
    BlitFillBuffer = 22,
    BlitCopyBufferToTexture = 23,
    BlitCopyTextureToBuffer = 24,
    BlitCopyTextureToTexture = 25,
    BlitGenerateMipmaps = 26,

    BeginRenderPass = 40,
    SetRenderPipeline = 41,
    SetViewport = 42,
    SetViewports = 43,
    SetScissorRect = 44,
    SetScissorRects = 45,
    SetCullMode = 46,
    SetFrontFacingWinding = 47,
    SetTriangleFillMode = 48,
    SetDepthStencilState = 49,
    SetDepthBias = 50,
    SetDepthClipMode = 51,
    SetStencilRef = 52,
    SetBlendColor = 53,

    SetVertexBuffer = 60,
    SetVertexBufferOffset = 61,
    SetVertexBytes = 62,
    SetVertexTexture = 63,
    SetVertexSampler = 64,
    SetFragmentBuffer = 65,
    SetFragmentBufferOffset = 66,
    SetFragmentBytes = 67,
    SetFragmentTexture = 68,
    SetFragmentSampler = 69,

    DrawPrimitives = 70,
    DrawIndexedPrimitives = 71,
    DrawPrimitivesIndirect = 72,
    DrawIndexedPrimitivesIndirect = 73,

    // Display presentation command (gated by KMTL_FEAT_DISPLAY).
    PresentDrawable = 80,
}

impl KmtlCmdOp {
    pub fn from_u16(v: u16) -> Option<Self> {
        match v {
            1 => Some(Self::BeginCompute),
            2 => Some(Self::EndEncoder),
            3 => Some(Self::SetPipeline),
            4 => Some(Self::SetBuffer),
            5 => Some(Self::SetBufferOffset),
            6 => Some(Self::SetBytes),
            7 => Some(Self::SetTgMem),
            8 => Some(Self::DispatchThreadgroups),
            9 => Some(Self::DispatchThreads),
            10 => Some(Self::DispatchIndirect),
            11 => Some(Self::MemoryBarrier),
            12 => Some(Self::SetComputeTexture),
            13 => Some(Self::SetComputeSampler),
            20 => Some(Self::BeginBlit),
            21 => Some(Self::BlitCopyBuffer),
            22 => Some(Self::BlitFillBuffer),
            23 => Some(Self::BlitCopyBufferToTexture),
            24 => Some(Self::BlitCopyTextureToBuffer),
            25 => Some(Self::BlitCopyTextureToTexture),
            26 => Some(Self::BlitGenerateMipmaps),
            40 => Some(Self::BeginRenderPass),
            41 => Some(Self::SetRenderPipeline),
            42 => Some(Self::SetViewport),
            43 => Some(Self::SetViewports),
            44 => Some(Self::SetScissorRect),
            45 => Some(Self::SetScissorRects),
            46 => Some(Self::SetCullMode),
            47 => Some(Self::SetFrontFacingWinding),
            48 => Some(Self::SetTriangleFillMode),
            49 => Some(Self::SetDepthStencilState),
            50 => Some(Self::SetDepthBias),
            51 => Some(Self::SetDepthClipMode),
            52 => Some(Self::SetStencilRef),
            53 => Some(Self::SetBlendColor),
            60 => Some(Self::SetVertexBuffer),
            61 => Some(Self::SetVertexBufferOffset),
            62 => Some(Self::SetVertexBytes),
            63 => Some(Self::SetVertexTexture),
            64 => Some(Self::SetVertexSampler),
            65 => Some(Self::SetFragmentBuffer),
            66 => Some(Self::SetFragmentBufferOffset),
            67 => Some(Self::SetFragmentBytes),
            68 => Some(Self::SetFragmentTexture),
            69 => Some(Self::SetFragmentSampler),
            70 => Some(Self::DrawPrimitives),
            71 => Some(Self::DrawIndexedPrimitives),
            72 => Some(Self::DrawPrimitivesIndirect),
            73 => Some(Self::DrawIndexedPrimitivesIndirect),
            80 => Some(Self::PresentDrawable),
            _ => None,
        }
    }
}

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> Option<u16> {
    let end = off.checked_add(2)?;
    let slice: [u8; 2] = b.get(off..end)?.try_into().ok()?;
    Some(u16::from_le_bytes(slice))
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let slice: [u8; 4] = b.get(off..end)?.try_into().ok()?;
    Some(u32::from_le_bytes(slice))
}

#[inline]
fn read_f32_le(b: &[u8], off: usize) -> Option<f32> {
    Some(f32::from_bits(read_u32_le(b, off)?))
}

#[inline]
fn read_i32_le(b: &[u8], off: usize) -> Option<i32> {
    let end = off.checked_add(4)?;
    let slice: [u8; 4] = b.get(off..end)?.try_into().ok()?;
    Some(i32::from_le_bytes(slice))
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> Option<u64> {
    let end = off.checked_add(8)?;
    let slice: [u8; 8] = b.get(off..end)?.try_into().ok()?;
    Some(u64::from_le_bytes(slice))
}

#[inline]
fn read_i64_le(b: &[u8], off: usize) -> Option<i64> {
    let end = off.checked_add(8)?;
    let slice: [u8; 8] = b.get(off..end)?.try_into().ok()?;
    Some(i64::from_le_bytes(slice))
}

#[inline]
pub fn align_up_u64(v: u64, align: u64) -> Option<u64> {
    if align <= 1 {
        return Some(v);
    }
    let rem = v % align;
    if rem == 0 {
        Some(v)
    } else {
        v.checked_add(align - rem)
    }
}

#[inline]
pub fn align_up_usize(v: usize, align: usize) -> Option<usize> {
    if align <= 1 {
        return Some(v);
    }
    let rem = v % align;
    if rem == 0 {
        Some(v)
    } else {
        v.checked_add(align - rem)
    }
}

/// VirtIO device-specific PCI configuration space (64 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KmtlDeviceConfig {
    pub magic: u32,
    pub version: u32,
    pub host_page_size: u32,
    pub flags: u32,
    pub max_buffer_length: u64,
    pub recommended_max_working_set_size: u64,
    pub shm_aperture_bytes: u64,
    pub max_threads_per_threadgroup: [u32; 3],
    pub max_threadgroup_memory_length: u32,
    pub registry_id: u64,
}

impl KmtlDeviceConfig {
    pub fn encode(&self) -> [u8; KMTL_DEV_CFG_LEN] {
        let mut out = [0u8; KMTL_DEV_CFG_LEN];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4..8].copy_from_slice(&self.version.to_le_bytes());
        out[8..12].copy_from_slice(&self.host_page_size.to_le_bytes());
        out[12..16].copy_from_slice(&self.flags.to_le_bytes());
        out[16..24].copy_from_slice(&self.max_buffer_length.to_le_bytes());
        out[24..32].copy_from_slice(&self.recommended_max_working_set_size.to_le_bytes());
        out[32..40].copy_from_slice(&self.shm_aperture_bytes.to_le_bytes());
        out[40..44].copy_from_slice(&self.max_threads_per_threadgroup[0].to_le_bytes());
        out[44..48].copy_from_slice(&self.max_threads_per_threadgroup[1].to_le_bytes());
        out[48..52].copy_from_slice(&self.max_threads_per_threadgroup[2].to_le_bytes());
        out[52..56].copy_from_slice(&self.max_threadgroup_memory_length.to_le_bytes());
        out[56..64].copy_from_slice(&self.registry_id.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < KMTL_DEV_CFG_LEN {
            return None;
        }
        Some(Self {
            magic: read_u32_le(b, 0)?,
            version: read_u32_le(b, 4)?,
            host_page_size: read_u32_le(b, 8)?,
            flags: read_u32_le(b, 12)?,
            max_buffer_length: read_u64_le(b, 16)?,
            recommended_max_working_set_size: read_u64_le(b, 24)?,
            shm_aperture_bytes: read_u64_le(b, 32)?,
            max_threads_per_threadgroup: [
                read_u32_le(b, 40)?,
                read_u32_le(b, 44)?,
                read_u32_le(b, 48)?,
            ],
            max_threadgroup_memory_length: read_u32_le(b, 52)?,
            registry_id: read_u64_le(b, 56)?,
        })
    }
}

/// Request header placed at the start of every VQ0 readable chain (40 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KmtlReqHdr {
    pub magic: u32,
    pub version: u32,
    pub opcode: u32,
    pub client_id: u32,
    pub handle: u64,
    pub arg0: u64,
    pub arg1: u64,
}

impl KmtlReqHdr {
    pub fn new(opcode: KmtlOpcode, client_id: u32, handle: u64, arg0: u64, arg1: u64) -> Self {
        Self {
            magic: KMTL_MAGIC,
            version: KMTL_PROTO_VERSION,
            opcode: opcode as u32,
            client_id,
            handle,
            arg0,
            arg1,
        }
    }

    pub fn encode(&self) -> [u8; KMTL_REQ_HDR_LEN] {
        let mut out = [0u8; KMTL_REQ_HDR_LEN];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4..8].copy_from_slice(&self.version.to_le_bytes());
        out[8..12].copy_from_slice(&self.opcode.to_le_bytes());
        out[12..16].copy_from_slice(&self.client_id.to_le_bytes());
        out[16..24].copy_from_slice(&self.handle.to_le_bytes());
        out[24..32].copy_from_slice(&self.arg0.to_le_bytes());
        out[32..40].copy_from_slice(&self.arg1.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < KMTL_REQ_HDR_LEN {
            return None;
        }
        Some(Self {
            magic: read_u32_le(b, 0)?,
            version: read_u32_le(b, 4)?,
            opcode: read_u32_le(b, 8)?,
            client_id: read_u32_le(b, 12)?,
            handle: read_u64_le(b, 16)?,
            arg0: read_u64_le(b, 24)?,
            arg1: read_u64_le(b, 32)?,
        })
    }
}

/// Response header placed at the start of every VQ0 writable chain (32 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KmtlRespHdr {
    pub status: i32,
    pub extra_len: u32,
    pub handle: u64,
    pub arg0: u64,
    pub arg1: u64,
}

impl KmtlRespHdr {
    pub fn ok(handle: u64, arg0: u64, arg1: u64, extra_len: u32) -> Self {
        Self {
            status: KmtlStatus::Ok as i32,
            extra_len,
            handle,
            arg0,
            arg1,
        }
    }

    pub fn err(status: KmtlStatus, extra_len: u32) -> Self {
        Self {
            status: status as i32,
            extra_len,
            handle: 0,
            arg0: 0,
            arg1: 0,
        }
    }

    pub fn encode(&self) -> [u8; KMTL_RESP_HDR_LEN] {
        let mut out = [0u8; KMTL_RESP_HDR_LEN];
        out[0..4].copy_from_slice(&self.status.to_le_bytes());
        out[4..8].copy_from_slice(&self.extra_len.to_le_bytes());
        out[8..16].copy_from_slice(&self.handle.to_le_bytes());
        out[16..24].copy_from_slice(&self.arg0.to_le_bytes());
        out[24..32].copy_from_slice(&self.arg1.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < KMTL_RESP_HDR_LEN {
            return None;
        }
        Some(Self {
            status: read_i32_le(b, 0)?,
            extra_len: read_u32_le(b, 4)?,
            handle: read_u64_le(b, 8)?,
            arg0: read_u64_le(b, 16)?,
            arg1: read_u64_le(b, 24)?,
        })
    }
}

/// Returned as extra payload for `KMTL_OP_GET_DEVICE_INFO` (256 bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KmtlDeviceInfo {
    pub name: String,
    pub registry_id: u64,
    pub max_buffer_length: u64,
    pub recommended_max_working_set_size: u64,
    pub shm_aperture_bytes: u64,
    pub gpu_family_mask: u64,
    pub max_threads_per_threadgroup: [u32; 3],
    pub max_threadgroup_memory_length: u32,
    pub host_page_size: u32,
    pub flags: u32,
}

impl KmtlDeviceInfo {
    pub fn encode(&self) -> [u8; KMTL_DEV_INFO_LEN] {
        let mut out = [0u8; KMTL_DEV_INFO_LEN];
        let name_bytes = self.name.as_bytes();
        let copy_len = name_bytes.len().min(127);
        out[..copy_len].copy_from_slice(&name_bytes[..copy_len]);
        out[128..136].copy_from_slice(&self.registry_id.to_le_bytes());
        out[136..144].copy_from_slice(&self.max_buffer_length.to_le_bytes());
        out[144..152].copy_from_slice(&self.recommended_max_working_set_size.to_le_bytes());
        out[152..160].copy_from_slice(&self.shm_aperture_bytes.to_le_bytes());
        out[160..168].copy_from_slice(&self.gpu_family_mask.to_le_bytes());
        out[168..172].copy_from_slice(&self.max_threads_per_threadgroup[0].to_le_bytes());
        out[172..176].copy_from_slice(&self.max_threads_per_threadgroup[1].to_le_bytes());
        out[176..180].copy_from_slice(&self.max_threads_per_threadgroup[2].to_le_bytes());
        out[180..184].copy_from_slice(&self.max_threadgroup_memory_length.to_le_bytes());
        out[184..188].copy_from_slice(&self.host_page_size.to_le_bytes());
        out[188..192].copy_from_slice(&self.flags.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < KMTL_DEV_INFO_LEN {
            return None;
        }
        let name_end = b[..128].iter().position(|&c| c == 0).unwrap_or(128);
        let name = String::from_utf8_lossy(&b[..name_end]).into_owned();
        Some(Self {
            name,
            registry_id: read_u64_le(b, 128)?,
            max_buffer_length: read_u64_le(b, 136)?,
            recommended_max_working_set_size: read_u64_le(b, 144)?,
            shm_aperture_bytes: read_u64_le(b, 152)?,
            gpu_family_mask: read_u64_le(b, 160)?,
            max_threads_per_threadgroup: [
                read_u32_le(b, 168)?,
                read_u32_le(b, 172)?,
                read_u32_le(b, 176)?,
            ],
            max_threadgroup_memory_length: read_u32_le(b, 180)?,
            host_page_size: read_u32_le(b, 184)?,
            flags: read_u32_le(b, 188)?,
        })
    }
}

/// Compile options prefix for `KMTL_OP_CREATE_LIBRARY_SOURCE` (24 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KmtlCompileOpts {
    pub fast_math: u32,
    pub language_version: u32,
    pub source_len: u32,
    pub num_macros: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KmtlMacro {
    pub key: String,
    pub val: String,
}

impl KmtlCompileOpts {
    pub const WIRE_LEN: usize = 24;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..4].copy_from_slice(&self.fast_math.to_le_bytes());
        out[4..8].copy_from_slice(&self.language_version.to_le_bytes());
        out[8..12].copy_from_slice(&self.source_len.to_le_bytes());
        out[12..16].copy_from_slice(&self.num_macros.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            fast_math: read_u32_le(b, 0)?,
            language_version: read_u32_le(b, 4)?,
            source_len: read_u32_le(b, 8)?,
            num_macros: read_u32_le(b, 12)?,
        })
    }
}

/// Header for `KMTL_OP_CREATE_FUNCTION` payload (16 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KmtlFunctionReq {
    pub name_len: u32,
    pub num_constants: u32,
}

impl KmtlFunctionReq {
    pub const WIRE_LEN: usize = 16;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..4].copy_from_slice(&self.name_len.to_le_bytes());
        out[4..8].copy_from_slice(&self.num_constants.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            name_len: read_u32_le(b, 0)?,
            num_constants: read_u32_le(b, 4)?,
        })
    }
}

/// Serialized `MTLFunctionConstantValues` entry header (16 bytes + value padded to 8B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KmtlFuncConst {
    pub index: u32,
    pub data_type: u32,
    pub value_len: u32,
}

impl KmtlFuncConst {
    pub const WIRE_LEN: usize = 16;

    pub fn encode(&self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..4].copy_from_slice(&self.index.to_le_bytes());
        out[4..8].copy_from_slice(&self.data_type.to_le_bytes());
        out[8..12].copy_from_slice(&self.value_len.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        if b.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            index: read_u32_le(b, 0)?,
            data_type: read_u32_le(b, 4)?,
            value_len: read_u32_le(b, 8)?,
        })
    }

    /// Expected byte length for standard Apple `MTLDataType` enum values.
    pub fn expected_type_size(data_type: u32) -> Option<usize> {
        match data_type {
            // MTLDataTypeBool (53), Char (45), UChar (49)
            45 | 49 | 53 => Some(1),
            // Short (37), UShort (41), Half (16)
            16 | 37 | 41 => Some(2),
            // Float (3), Int (29), UInt (33)
            3 | 29 | 33 => Some(4),
            // Float2 (4), Int2 (30), UInt2 (34), Half4 (19), Long (81), ULong (85)
            4 | 19 | 30 | 34 | 81 | 85 => Some(8),
            // Float3 (5), Int3 (31), UInt3 (35)
            5 | 31 | 35 => Some(12),
            // Float4 (6), Int4 (32), UInt4 (36)
            6 | 32 | 36 => Some(16),
            _ => None,
        }
    }
}

/// Decoded command from a `KMTL_OP_COMMIT_COMMAND_BUFFER` byte stream.
#[derive(Debug, Clone, PartialEq)]
pub enum KmtlCmd {
    BeginCompute,
    EndEncoder,
    SetPipeline {
        pso_handle: u64,
    },
    SetBuffer {
        index: u32,
        buf_handle: u64,
        offset: u64,
    },
    SetBufferOffset {
        index: u32,
        offset: u64,
    },
    SetBytes {
        index: u32,
        bytes: Vec<u8>,
    },
    SetTgMem {
        index: u32,
        length: u32,
    },
    DispatchThreadgroups {
        grid: [u64; 3],
        threads: [u64; 3],
    },
    DispatchThreads {
        grid: [u64; 3],
        threads: [u64; 3],
    },
    DispatchIndirect {
        buf_handle: u64,
        offset: u64,
        threads: [u64; 3],
    },
    MemoryBarrier {
        scope: u32,
    },
    SetComputeTexture {
        index: u32,
        tex_handle: u64,
    },
    SetComputeSampler {
        index: u32,
        flags: u32,
        sampler_handle: u64,
        lod_min: f32,
        lod_max: f32,
    },
    BeginBlit,
    BlitCopyBuffer {
        src_handle: u64,
        src_offset: u64,
        dst_handle: u64,
        dst_offset: u64,
        size: u64,
    },
    BlitFillBuffer {
        dst_handle: u64,
        offset: u64,
        size: u64,
        value: u8,
    },
    BlitCopyBufferToTexture(KmtlBlitBufTex),
    BlitCopyTextureToBuffer(KmtlBlitBufTex),
    BlitCopyTextureToTexture(KmtlBlitTexTex),
    BlitGenerateMipmaps {
        tex_handle: u64,
    },
    BeginRenderPass(KmtlBeginRenderPass),
    SetRenderPipeline {
        pso_handle: u64,
    },
    SetViewport(KmtlViewportData),
    SetViewports(Vec<KmtlViewportData>),
    SetScissorRect(KmtlScissorData),
    SetScissorRects(Vec<KmtlScissorData>),
    SetCullMode {
        mode: u32,
    },
    SetFrontFacingWinding {
        winding: u32,
    },
    SetTriangleFillMode {
        mode: u32,
    },
    SetDepthStencilState {
        state_handle: u64,
    },
    SetDepthBias {
        depth_bias: f32,
        slope_scale: f32,
        clamp: f32,
    },
    SetDepthClipMode {
        mode: u32,
    },
    SetStencilRef {
        front: u32,
        back: u32,
        separate: bool,
    },
    SetBlendColor {
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    },
    SetVertexBuffer {
        index: u32,
        buf_handle: u64,
        offset: u64,
    },
    SetVertexBufferOffset {
        index: u32,
        offset: u64,
    },
    SetVertexBytes {
        index: u32,
        bytes: Vec<u8>,
    },
    SetVertexTexture {
        index: u32,
        tex_handle: u64,
    },
    SetVertexSampler {
        index: u32,
        flags: u32,
        sampler_handle: u64,
        lod_min: f32,
        lod_max: f32,
    },
    SetFragmentBuffer {
        index: u32,
        buf_handle: u64,
        offset: u64,
    },
    SetFragmentBufferOffset {
        index: u32,
        offset: u64,
    },
    SetFragmentBytes {
        index: u32,
        bytes: Vec<u8>,
    },
    SetFragmentTexture {
        index: u32,
        tex_handle: u64,
    },
    SetFragmentSampler {
        index: u32,
        flags: u32,
        sampler_handle: u64,
        lod_min: f32,
        lod_max: f32,
    },
    DrawPrimitives {
        primitive_type: u32,
        vertex_start: u64,
        vertex_count: u64,
        instance_count: u64,
        base_instance: u64,
    },
    DrawIndexedPrimitives {
        primitive_type: u32,
        index_type: u32,
        index_count: u64,
        index_buf_handle: u64,
        index_buf_offset: u64,
        instance_count: u64,
        base_vertex: i64,
        base_instance: u64,
    },
    DrawPrimitivesIndirect {
        primitive_type: u32,
        buf_handle: u64,
        buf_offset: u64,
    },
    DrawIndexedPrimitivesIndirect {
        primitive_type: u32,
        index_type: u32,
        index_buf_handle: u64,
        index_buf_offset: u64,
        indirect_buf_handle: u64,
        indirect_buf_offset: u64,
    },
    PresentDrawable(KmtlCmdPresentDrawable),
}

fn encode_blit_buf_tex(out: &mut Vec<u8>, c: &KmtlBlitBufTex) {
    out.extend_from_slice(&c.buf_handle.to_le_bytes());
    out.extend_from_slice(&c.buf_offset.to_le_bytes());
    out.extend_from_slice(&c.bytes_per_row.to_le_bytes());
    out.extend_from_slice(&c.bytes_per_image.to_le_bytes());
    out.extend_from_slice(&c.tex_handle.to_le_bytes());
    out.extend_from_slice(&c.slice.to_le_bytes());
    out.extend_from_slice(&c.level.to_le_bytes());
    out.extend_from_slice(&c.ox.to_le_bytes());
    out.extend_from_slice(&c.oy.to_le_bytes());
    out.extend_from_slice(&c.oz.to_le_bytes());
    out.extend_from_slice(&c.w.to_le_bytes());
    out.extend_from_slice(&c.h.to_le_bytes());
    out.extend_from_slice(&c.d.to_le_bytes());
    out.extend_from_slice(&c.options.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
}

fn decode_blit_buf_tex(rec: &[u8]) -> Option<KmtlBlitBufTex> {
    if rec.len() < 88 {
        return None;
    }
    Some(KmtlBlitBufTex {
        buf_handle: read_u64_le(rec, 8)?,
        buf_offset: read_u64_le(rec, 16)?,
        bytes_per_row: read_u64_le(rec, 24)?,
        bytes_per_image: read_u64_le(rec, 32)?,
        tex_handle: read_u64_le(rec, 40)?,
        slice: read_u32_le(rec, 48)?,
        level: read_u32_le(rec, 52)?,
        ox: read_u32_le(rec, 56)?,
        oy: read_u32_le(rec, 60)?,
        oz: read_u32_le(rec, 64)?,
        w: read_u32_le(rec, 68)?,
        h: read_u32_le(rec, 72)?,
        d: read_u32_le(rec, 76)?,
        options: read_u32_le(rec, 80)?,
    })
}

impl KmtlCmd {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let push_hdr_flags = |buf: &mut Vec<u8>, op: KmtlCmdOp, flags: u16, size: u32| {
            buf.extend_from_slice(&(op as u16).to_le_bytes());
            buf.extend_from_slice(&flags.to_le_bytes());
            buf.extend_from_slice(&size.to_le_bytes());
        };
        let push_hdr = |buf: &mut Vec<u8>, op: KmtlCmdOp, size: u32| {
            push_hdr_flags(buf, op, 0, size);
        };
        match self {
            Self::BeginCompute => push_hdr(&mut out, KmtlCmdOp::BeginCompute, 8),
            Self::EndEncoder => push_hdr(&mut out, KmtlCmdOp::EndEncoder, 8),
            Self::BeginBlit => push_hdr(&mut out, KmtlCmdOp::BeginBlit, 8),
            Self::SetPipeline { pso_handle } => {
                push_hdr(&mut out, KmtlCmdOp::SetPipeline, 16);
                out.extend_from_slice(&pso_handle.to_le_bytes());
            }
            Self::SetBuffer {
                index,
                buf_handle,
                offset,
            } => {
                push_hdr(&mut out, KmtlCmdOp::SetBuffer, 32);
                out.extend_from_slice(&index.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&buf_handle.to_le_bytes());
                out.extend_from_slice(&offset.to_le_bytes());
            }
            Self::SetBufferOffset { index, offset } => {
                push_hdr(&mut out, KmtlCmdOp::SetBufferOffset, 24);
                out.extend_from_slice(&index.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&offset.to_le_bytes());
            }
            Self::SetBytes { index, bytes } => {
                let raw_len = 16usize.saturating_add(bytes.len());
                let padded = align_up_usize(raw_len, 8).unwrap_or(raw_len);
                push_hdr(&mut out, KmtlCmdOp::SetBytes, padded as u32);
                out.extend_from_slice(&index.to_le_bytes());
                out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                out.extend_from_slice(bytes);
                out.resize(padded, 0);
            }
            Self::SetTgMem { index, length } => {
                push_hdr(&mut out, KmtlCmdOp::SetTgMem, 16);
                out.extend_from_slice(&index.to_le_bytes());
                out.extend_from_slice(&length.to_le_bytes());
            }
            Self::DispatchThreadgroups { grid, threads } => {
                push_hdr(&mut out, KmtlCmdOp::DispatchThreadgroups, 56);
                for &v in grid {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                for &v in threads {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::DispatchThreads { grid, threads } => {
                push_hdr(&mut out, KmtlCmdOp::DispatchThreads, 56);
                for &v in grid {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                for &v in threads {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::DispatchIndirect {
                buf_handle,
                offset,
                threads,
            } => {
                push_hdr(&mut out, KmtlCmdOp::DispatchIndirect, 48);
                out.extend_from_slice(&buf_handle.to_le_bytes());
                out.extend_from_slice(&offset.to_le_bytes());
                for &v in threads {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::MemoryBarrier { scope } => {
                push_hdr(&mut out, KmtlCmdOp::MemoryBarrier, 16);
                out.extend_from_slice(&scope.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            Self::SetComputeTexture { index, tex_handle } => {
                push_hdr(&mut out, KmtlCmdOp::SetComputeTexture, 24);
                out.extend_from_slice(&index.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&tex_handle.to_le_bytes());
            }
            Self::SetComputeSampler {
                index,
                flags,
                sampler_handle,
                lod_min,
                lod_max,
            } => {
                push_hdr(&mut out, KmtlCmdOp::SetComputeSampler, 32);
                out.extend_from_slice(&index.to_le_bytes());
                out.extend_from_slice(&flags.to_le_bytes());
                out.extend_from_slice(&sampler_handle.to_le_bytes());
                out.extend_from_slice(&lod_min.to_bits().to_le_bytes());
                out.extend_from_slice(&lod_max.to_bits().to_le_bytes());
            }
            Self::BlitCopyBuffer {
                src_handle,
                src_offset,
                dst_handle,
                dst_offset,
                size,
            } => {
                push_hdr(&mut out, KmtlCmdOp::BlitCopyBuffer, 48);
                out.extend_from_slice(&src_handle.to_le_bytes());
                out.extend_from_slice(&src_offset.to_le_bytes());
                out.extend_from_slice(&dst_handle.to_le_bytes());
                out.extend_from_slice(&dst_offset.to_le_bytes());
                out.extend_from_slice(&size.to_le_bytes());
            }
            Self::BlitFillBuffer {
                dst_handle,
                offset,
                size,
                value,
            } => {
                push_hdr(&mut out, KmtlCmdOp::BlitFillBuffer, 40);
                out.extend_from_slice(&dst_handle.to_le_bytes());
                out.extend_from_slice(&offset.to_le_bytes());
                out.extend_from_slice(&size.to_le_bytes());
                out.push(*value);
                out.extend_from_slice(&[0u8; 7]);
            }
            Self::BlitCopyBufferToTexture(c) => {
                push_hdr(&mut out, KmtlCmdOp::BlitCopyBufferToTexture, 88);
                encode_blit_buf_tex(&mut out, c);
            }
            Self::BlitCopyTextureToBuffer(c) => {
                push_hdr(&mut out, KmtlCmdOp::BlitCopyTextureToBuffer, 88);
                encode_blit_buf_tex(&mut out, c);
            }
            Self::BlitCopyTextureToTexture(c) => {
                push_hdr(&mut out, KmtlCmdOp::BlitCopyTextureToTexture, 80);
                out.extend_from_slice(&c.src_handle.to_le_bytes());
                out.extend_from_slice(&c.dst_handle.to_le_bytes());
                out.extend_from_slice(&c.src_slice.to_le_bytes());
                out.extend_from_slice(&c.src_level.to_le_bytes());
                out.extend_from_slice(&c.src_x.to_le_bytes());
                out.extend_from_slice(&c.src_y.to_le_bytes());
                out.extend_from_slice(&c.src_z.to_le_bytes());
                out.extend_from_slice(&c.w.to_le_bytes());
                out.extend_from_slice(&c.h.to_le_bytes());
                out.extend_from_slice(&c.d.to_le_bytes());
                out.extend_from_slice(&c.dst_slice.to_le_bytes());
                out.extend_from_slice(&c.dst_level.to_le_bytes());
                out.extend_from_slice(&c.dst_x.to_le_bytes());
                out.extend_from_slice(&c.dst_y.to_le_bytes());
                out.extend_from_slice(&c.dst_z.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            Self::BlitGenerateMipmaps { tex_handle } => {
                push_hdr(&mut out, KmtlCmdOp::BlitGenerateMipmaps, 16);
                out.extend_from_slice(&tex_handle.to_le_bytes());
            }
            Self::BeginRenderPass(rp) => {
                let total = 144 + rp.colors.len() * KmtlRpColorAttach::WIRE_LEN;
                push_hdr(&mut out, KmtlCmdOp::BeginRenderPass, total as u32);
                out.extend_from_slice(&(rp.colors.len() as u32).to_le_bytes());
                out.extend_from_slice(&rp.flags.to_le_bytes());
                out.extend_from_slice(&rp.rt_width.to_le_bytes());
                out.extend_from_slice(&rp.rt_height.to_le_bytes());
                out.extend_from_slice(&rp.rt_array_length.to_le_bytes());
                out.extend_from_slice(&rp.default_sample_count.to_le_bytes());
                out.extend_from_slice(&rp.depth.encode());
                out.extend_from_slice(&rp.stencil.encode());
                for ca in &rp.colors {
                    out.extend_from_slice(&ca.encode());
                }
            }
            Self::SetRenderPipeline { pso_handle } => {
                push_hdr(&mut out, KmtlCmdOp::SetRenderPipeline, 16);
                out.extend_from_slice(&pso_handle.to_le_bytes());
            }
            Self::SetViewport(vp) => {
                push_hdr(&mut out, KmtlCmdOp::SetViewport, 56);
                out.extend_from_slice(&vp.encode());
            }
            Self::SetViewports(vps) => {
                let total = 16 + vps.len() * KmtlViewportData::WIRE_LEN;
                push_hdr(&mut out, KmtlCmdOp::SetViewports, total as u32);
                out.extend_from_slice(&(vps.len() as u32).to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                for vp in vps {
                    out.extend_from_slice(&vp.encode());
                }
            }
            Self::SetScissorRect(sr) => {
                push_hdr(&mut out, KmtlCmdOp::SetScissorRect, 40);
                out.extend_from_slice(&sr.encode());
            }
            Self::SetScissorRects(srs) => {
                let total = 16 + srs.len() * KmtlScissorData::WIRE_LEN;
                push_hdr(&mut out, KmtlCmdOp::SetScissorRects, total as u32);
                out.extend_from_slice(&(srs.len() as u32).to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                for sr in srs {
                    out.extend_from_slice(&sr.encode());
                }
            }
            Self::SetCullMode { mode } => {
                push_hdr(&mut out, KmtlCmdOp::SetCullMode, 16);
                out.extend_from_slice(&mode.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            Self::SetFrontFacingWinding { winding } => {
                push_hdr(&mut out, KmtlCmdOp::SetFrontFacingWinding, 16);
                out.extend_from_slice(&winding.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            Self::SetTriangleFillMode { mode } => {
                push_hdr(&mut out, KmtlCmdOp::SetTriangleFillMode, 16);
                out.extend_from_slice(&mode.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            Self::SetDepthStencilState { state_handle } => {
                push_hdr(&mut out, KmtlCmdOp::SetDepthStencilState, 16);
                out.extend_from_slice(&state_handle.to_le_bytes());
            }
            Self::SetDepthBias {
                depth_bias,
                slope_scale,
                clamp,
            } => {
                push_hdr(&mut out, KmtlCmdOp::SetDepthBias, 24);
                out.extend_from_slice(&depth_bias.to_bits().to_le_bytes());
                out.extend_from_slice(&slope_scale.to_bits().to_le_bytes());
                out.extend_from_slice(&clamp.to_bits().to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            Self::SetDepthClipMode { mode } => {
                push_hdr(&mut out, KmtlCmdOp::SetDepthClipMode, 16);
                out.extend_from_slice(&mode.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            Self::SetStencilRef {
                front,
                back,
                separate,
            } => {
                push_hdr_flags(&mut out, KmtlCmdOp::SetStencilRef, u16::from(*separate), 16);
                out.extend_from_slice(&front.to_le_bytes());
                out.extend_from_slice(&back.to_le_bytes());
            }
            Self::SetBlendColor { r, g, b, a } => {
                push_hdr(&mut out, KmtlCmdOp::SetBlendColor, 24);
                out.extend_from_slice(&r.to_bits().to_le_bytes());
                out.extend_from_slice(&g.to_bits().to_le_bytes());
                out.extend_from_slice(&b.to_bits().to_le_bytes());
                out.extend_from_slice(&a.to_bits().to_le_bytes());
            }
            Self::SetVertexBuffer {
                index,
                buf_handle,
                offset,
            } => {
                push_hdr(&mut out, KmtlCmdOp::SetVertexBuffer, 32);
                out.extend_from_slice(&index.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&buf_handle.to_le_bytes());
                out.extend_from_slice(&offset.to_le_bytes());
            }
            Self::SetVertexBufferOffset { index, offset } => {
                push_hdr(&mut out, KmtlCmdOp::SetVertexBufferOffset, 24);
                out.extend_from_slice(&index.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&offset.to_le_bytes());
            }
            Self::SetVertexBytes { index, bytes } => {
                let raw_len = 16usize.saturating_add(bytes.len());
                let padded = align_up_usize(raw_len, 8).unwrap_or(raw_len);
                push_hdr(&mut out, KmtlCmdOp::SetVertexBytes, padded as u32);
                out.extend_from_slice(&index.to_le_bytes());
                out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                out.extend_from_slice(bytes);
                out.resize(padded, 0);
            }
            Self::SetVertexTexture { index, tex_handle } => {
                push_hdr(&mut out, KmtlCmdOp::SetVertexTexture, 24);
                out.extend_from_slice(&index.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&tex_handle.to_le_bytes());
            }
            Self::SetVertexSampler {
                index,
                flags,
                sampler_handle,
                lod_min,
                lod_max,
            } => {
                push_hdr(&mut out, KmtlCmdOp::SetVertexSampler, 32);
                out.extend_from_slice(&index.to_le_bytes());
                out.extend_from_slice(&flags.to_le_bytes());
                out.extend_from_slice(&sampler_handle.to_le_bytes());
                out.extend_from_slice(&lod_min.to_bits().to_le_bytes());
                out.extend_from_slice(&lod_max.to_bits().to_le_bytes());
            }
            Self::SetFragmentBuffer {
                index,
                buf_handle,
                offset,
            } => {
                push_hdr(&mut out, KmtlCmdOp::SetFragmentBuffer, 32);
                out.extend_from_slice(&index.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&buf_handle.to_le_bytes());
                out.extend_from_slice(&offset.to_le_bytes());
            }
            Self::SetFragmentBufferOffset { index, offset } => {
                push_hdr(&mut out, KmtlCmdOp::SetFragmentBufferOffset, 24);
                out.extend_from_slice(&index.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&offset.to_le_bytes());
            }
            Self::SetFragmentBytes { index, bytes } => {
                let raw_len = 16usize.saturating_add(bytes.len());
                let padded = align_up_usize(raw_len, 8).unwrap_or(raw_len);
                push_hdr(&mut out, KmtlCmdOp::SetFragmentBytes, padded as u32);
                out.extend_from_slice(&index.to_le_bytes());
                out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                out.extend_from_slice(bytes);
                out.resize(padded, 0);
            }
            Self::SetFragmentTexture { index, tex_handle } => {
                push_hdr(&mut out, KmtlCmdOp::SetFragmentTexture, 24);
                out.extend_from_slice(&index.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&tex_handle.to_le_bytes());
            }
            Self::SetFragmentSampler {
                index,
                flags,
                sampler_handle,
                lod_min,
                lod_max,
            } => {
                push_hdr(&mut out, KmtlCmdOp::SetFragmentSampler, 32);
                out.extend_from_slice(&index.to_le_bytes());
                out.extend_from_slice(&flags.to_le_bytes());
                out.extend_from_slice(&sampler_handle.to_le_bytes());
                out.extend_from_slice(&lod_min.to_bits().to_le_bytes());
                out.extend_from_slice(&lod_max.to_bits().to_le_bytes());
            }
            Self::DrawPrimitives {
                primitive_type,
                vertex_start,
                vertex_count,
                instance_count,
                base_instance,
            } => {
                push_hdr(&mut out, KmtlCmdOp::DrawPrimitives, 48);
                out.extend_from_slice(&primitive_type.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&vertex_start.to_le_bytes());
                out.extend_from_slice(&vertex_count.to_le_bytes());
                out.extend_from_slice(&instance_count.to_le_bytes());
                out.extend_from_slice(&base_instance.to_le_bytes());
            }
            Self::DrawIndexedPrimitives {
                primitive_type,
                index_type,
                index_count,
                index_buf_handle,
                index_buf_offset,
                instance_count,
                base_vertex,
                base_instance,
            } => {
                push_hdr(&mut out, KmtlCmdOp::DrawIndexedPrimitives, 64);
                out.extend_from_slice(&primitive_type.to_le_bytes());
                out.extend_from_slice(&index_type.to_le_bytes());
                out.extend_from_slice(&index_count.to_le_bytes());
                out.extend_from_slice(&index_buf_handle.to_le_bytes());
                out.extend_from_slice(&index_buf_offset.to_le_bytes());
                out.extend_from_slice(&instance_count.to_le_bytes());
                out.extend_from_slice(&base_vertex.to_le_bytes());
                out.extend_from_slice(&base_instance.to_le_bytes());
            }
            Self::DrawPrimitivesIndirect {
                primitive_type,
                buf_handle,
                buf_offset,
            } => {
                push_hdr(&mut out, KmtlCmdOp::DrawPrimitivesIndirect, 32);
                out.extend_from_slice(&primitive_type.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&buf_handle.to_le_bytes());
                out.extend_from_slice(&buf_offset.to_le_bytes());
            }
            Self::DrawIndexedPrimitivesIndirect {
                primitive_type,
                index_type,
                index_buf_handle,
                index_buf_offset,
                indirect_buf_handle,
                indirect_buf_offset,
            } => {
                push_hdr(&mut out, KmtlCmdOp::DrawIndexedPrimitivesIndirect, 48);
                out.extend_from_slice(&primitive_type.to_le_bytes());
                out.extend_from_slice(&index_type.to_le_bytes());
                out.extend_from_slice(&index_buf_handle.to_le_bytes());
                out.extend_from_slice(&index_buf_offset.to_le_bytes());
                out.extend_from_slice(&indirect_buf_handle.to_le_bytes());
                out.extend_from_slice(&indirect_buf_offset.to_le_bytes());
            }
            Self::PresentDrawable(p) => {
                push_hdr(&mut out, KmtlCmdOp::PresentDrawable, 48);
                out.extend_from_slice(&p.surface_handle.to_le_bytes());
                out.extend_from_slice(&p.drawable_id.to_le_bytes());
                out.extend_from_slice(&p.flags.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&p.target_time_ns.to_le_bytes());
                out.extend_from_slice(&p.min_duration_ns.to_le_bytes());
            }
        }
        out
    }

    pub fn decode_stream(stream: &[u8]) -> Result<Vec<Self>, &'static str> {
        if stream.len() > KMTL_MAX_CMD_PAYLOAD {
            return Err("command stream exceeds maximum payload size");
        }
        let mut cmds = Vec::new();
        let mut pos = 0usize;
        let mut set_bytes_total = 0usize;
        while pos < stream.len() {
            if cmds.len() >= KMTL_MAX_CMDS_PER_COMMIT {
                return Err("command stream exceeds maximum command count");
            }
            if stream.len() - pos < 8 {
                return Err("truncated command header");
            }
            let op_raw = read_u16_le(stream, pos).ok_or("truncated command opcode")?;
            let flags = read_u16_le(stream, pos + 2).ok_or("truncated command flags")?;
            let flags_ok = flags == 0
                || (op_raw == KmtlCmdOp::BeginCompute as u16 && flags == 1)
                || (op_raw == KmtlCmdOp::SetStencilRef as u16 && flags == 1);
            if !flags_ok {
                return Err("non-zero reserved command flags");
            }
            let size = read_u32_le(stream, pos + 4).ok_or("truncated command size")? as usize;
            if size < 8 || (size & 7) != 0 || size > stream.len() - pos {
                return Err("invalid or misaligned command size");
            }
            let rec = &stream[pos..pos + size];
            pos += size;

            let op = KmtlCmdOp::from_u16(op_raw).ok_or("unknown command opcode")?;
            let cmd = match op {
                KmtlCmdOp::BeginCompute => Self::BeginCompute,
                KmtlCmdOp::EndEncoder => Self::EndEncoder,
                KmtlCmdOp::BeginBlit => Self::BeginBlit,
                KmtlCmdOp::SetPipeline => {
                    if size < 16 {
                        return Err("truncated SetPipeline command");
                    }
                    Self::SetPipeline {
                        pso_handle: read_u64_le(rec, 8).ok_or("bad SetPipeline")?,
                    }
                }
                KmtlCmdOp::SetBuffer | KmtlCmdOp::SetVertexBuffer | KmtlCmdOp::SetFragmentBuffer => {
                    if size < 32 {
                        return Err("truncated SetBuffer command");
                    }
                    let index = read_u32_le(rec, 8).ok_or("bad SetBuffer")?;
                    if index >= KMTL_MAX_BUFFER_SLOTS {
                        return Err("buffer slot out of range");
                    }
                    let buf_handle = read_u64_le(rec, 16).ok_or("bad SetBuffer")?;
                    let offset = read_u64_le(rec, 24).ok_or("bad SetBuffer")?;
                    match op {
                        KmtlCmdOp::SetBuffer => Self::SetBuffer {
                            index,
                            buf_handle,
                            offset,
                        },
                        KmtlCmdOp::SetVertexBuffer => Self::SetVertexBuffer {
                            index,
                            buf_handle,
                            offset,
                        },
                        _ => Self::SetFragmentBuffer {
                            index,
                            buf_handle,
                            offset,
                        },
                    }
                }
                KmtlCmdOp::SetBufferOffset
                | KmtlCmdOp::SetVertexBufferOffset
                | KmtlCmdOp::SetFragmentBufferOffset => {
                    if size < 24 {
                        return Err("truncated SetBufferOffset command");
                    }
                    let index = read_u32_le(rec, 8).ok_or("bad SetBufferOffset")?;
                    if index >= KMTL_MAX_BUFFER_SLOTS {
                        return Err("buffer slot out of range");
                    }
                    let offset = read_u64_le(rec, 16).ok_or("bad SetBufferOffset")?;
                    match op {
                        KmtlCmdOp::SetBufferOffset => Self::SetBufferOffset { index, offset },
                        KmtlCmdOp::SetVertexBufferOffset => {
                            Self::SetVertexBufferOffset { index, offset }
                        }
                        _ => Self::SetFragmentBufferOffset { index, offset },
                    }
                }
                KmtlCmdOp::SetBytes | KmtlCmdOp::SetVertexBytes | KmtlCmdOp::SetFragmentBytes => {
                    if size < 16 {
                        return Err("truncated SetBytes command");
                    }
                    let index = read_u32_le(rec, 8).ok_or("bad SetBytes")?;
                    let len = read_u32_le(rec, 12).ok_or("bad SetBytes")?;
                    if index >= KMTL_MAX_BUFFER_SLOTS
                        || len == 0
                        || len > KMTL_MAX_SET_BYTES
                        || (16 + len as usize) > size
                    {
                        return Err("invalid SetBytes slot or length");
                    }
                    set_bytes_total = set_bytes_total.saturating_add(len as usize);
                    if set_bytes_total > KMTL_MAX_SET_BYTES_PER_COMMIT {
                        return Err("cumulative SetBytes payload exceeds limit");
                    }
                    let bytes = rec[16..16 + len as usize].to_vec();
                    match op {
                        KmtlCmdOp::SetBytes => Self::SetBytes { index, bytes },
                        KmtlCmdOp::SetVertexBytes => Self::SetVertexBytes { index, bytes },
                        _ => Self::SetFragmentBytes { index, bytes },
                    }
                }
                KmtlCmdOp::SetTgMem => {
                    if size < 16 {
                        return Err("truncated SetTgMem command");
                    }
                    let index = read_u32_le(rec, 8).ok_or("bad SetTgMem")?;
                    let length = read_u32_le(rec, 12).ok_or("bad SetTgMem")?;
                    if index >= KMTL_MAX_BUFFER_SLOTS || (length & 15) != 0 {
                        return Err("invalid SetTgMem slot or alignment");
                    }
                    Self::SetTgMem { index, length }
                }
                KmtlCmdOp::DispatchThreadgroups => {
                    if size < 56 {
                        return Err("truncated DispatchThreadgroups command");
                    }
                    Self::DispatchThreadgroups {
                        grid: [
                            read_u64_le(rec, 8).ok_or("bad dispatch")?,
                            read_u64_le(rec, 16).ok_or("bad dispatch")?,
                            read_u64_le(rec, 24).ok_or("bad dispatch")?,
                        ],
                        threads: [
                            read_u64_le(rec, 32).ok_or("bad dispatch")?,
                            read_u64_le(rec, 40).ok_or("bad dispatch")?,
                            read_u64_le(rec, 48).ok_or("bad dispatch")?,
                        ],
                    }
                }
                KmtlCmdOp::DispatchThreads => {
                    if size < 56 {
                        return Err("truncated DispatchThreads command");
                    }
                    Self::DispatchThreads {
                        grid: [
                            read_u64_le(rec, 8).ok_or("bad dispatch")?,
                            read_u64_le(rec, 16).ok_or("bad dispatch")?,
                            read_u64_le(rec, 24).ok_or("bad dispatch")?,
                        ],
                        threads: [
                            read_u64_le(rec, 32).ok_or("bad dispatch")?,
                            read_u64_le(rec, 40).ok_or("bad dispatch")?,
                            read_u64_le(rec, 48).ok_or("bad dispatch")?,
                        ],
                    }
                }
                KmtlCmdOp::DispatchIndirect => {
                    if size < 48 {
                        return Err("truncated DispatchIndirect command");
                    }
                    Self::DispatchIndirect {
                        buf_handle: read_u64_le(rec, 8).ok_or("bad dispatch indirect")?,
                        offset: read_u64_le(rec, 16).ok_or("bad dispatch indirect")?,
                        threads: [
                            read_u64_le(rec, 24).ok_or("bad dispatch indirect")?,
                            read_u64_le(rec, 32).ok_or("bad dispatch indirect")?,
                            read_u64_le(rec, 40).ok_or("bad dispatch indirect")?,
                        ],
                    }
                }
                KmtlCmdOp::MemoryBarrier => {
                    if size < 16 {
                        return Err("truncated MemoryBarrier command");
                    }
                    let scope = read_u32_le(rec, 8).ok_or("bad barrier")?;
                    if scope == 0 || (scope & !3) != 0 {
                        return Err("invalid memory barrier scope");
                    }
                    Self::MemoryBarrier { scope }
                }
                KmtlCmdOp::SetComputeTexture
                | KmtlCmdOp::SetVertexTexture
                | KmtlCmdOp::SetFragmentTexture => {
                    if size < 24 {
                        return Err("truncated SetTexture command");
                    }
                    let index = read_u32_le(rec, 8).ok_or("bad SetTexture")?;
                    if index >= KMTL_MAX_TEXTURE_SLOTS {
                        return Err("texture slot out of range");
                    }
                    let tex_handle = read_u64_le(rec, 16).ok_or("bad SetTexture")?;
                    match op {
                        KmtlCmdOp::SetComputeTexture => {
                            Self::SetComputeTexture { index, tex_handle }
                        }
                        KmtlCmdOp::SetVertexTexture => Self::SetVertexTexture { index, tex_handle },
                        _ => Self::SetFragmentTexture { index, tex_handle },
                    }
                }
                KmtlCmdOp::SetComputeSampler
                | KmtlCmdOp::SetVertexSampler
                | KmtlCmdOp::SetFragmentSampler => {
                    if size < 32 {
                        return Err("truncated SetSampler command");
                    }
                    let index = read_u32_le(rec, 8).ok_or("bad SetSampler")?;
                    if index >= KMTL_MAX_SAMPLER_SLOTS {
                        return Err("sampler slot out of range");
                    }
                    let sflags = read_u32_le(rec, 12).ok_or("bad SetSampler")?;
                    let sampler_handle = read_u64_le(rec, 16).ok_or("bad SetSampler")?;
                    let lod_min = read_f32_le(rec, 24).ok_or("bad SetSampler")?;
                    let lod_max = read_f32_le(rec, 28).ok_or("bad SetSampler")?;
                    match op {
                        KmtlCmdOp::SetComputeSampler => Self::SetComputeSampler {
                            index,
                            flags: sflags,
                            sampler_handle,
                            lod_min,
                            lod_max,
                        },
                        KmtlCmdOp::SetVertexSampler => Self::SetVertexSampler {
                            index,
                            flags: sflags,
                            sampler_handle,
                            lod_min,
                            lod_max,
                        },
                        _ => Self::SetFragmentSampler {
                            index,
                            flags: sflags,
                            sampler_handle,
                            lod_min,
                            lod_max,
                        },
                    }
                }
                KmtlCmdOp::BlitCopyBuffer => {
                    if size < 48 {
                        return Err("truncated BlitCopyBuffer command");
                    }
                    Self::BlitCopyBuffer {
                        src_handle: read_u64_le(rec, 8).ok_or("bad blit copy")?,
                        src_offset: read_u64_le(rec, 16).ok_or("bad blit copy")?,
                        dst_handle: read_u64_le(rec, 24).ok_or("bad blit copy")?,
                        dst_offset: read_u64_le(rec, 32).ok_or("bad blit copy")?,
                        size: read_u64_le(rec, 40).ok_or("bad blit copy")?,
                    }
                }
                KmtlCmdOp::BlitFillBuffer => {
                    if size < 40 {
                        return Err("truncated BlitFillBuffer command");
                    }
                    Self::BlitFillBuffer {
                        dst_handle: read_u64_le(rec, 8).ok_or("bad blit fill")?,
                        offset: read_u64_le(rec, 16).ok_or("bad blit fill")?,
                        size: read_u64_le(rec, 24).ok_or("bad blit fill")?,
                        value: *rec.get(32).ok_or("bad blit fill")?,
                    }
                }
                KmtlCmdOp::BlitCopyBufferToTexture => {
                    Self::BlitCopyBufferToTexture(
                        decode_blit_buf_tex(rec).ok_or("truncated BlitCopyBufferToTexture")?,
                    )
                }
                KmtlCmdOp::BlitCopyTextureToBuffer => {
                    Self::BlitCopyTextureToBuffer(
                        decode_blit_buf_tex(rec).ok_or("truncated BlitCopyTextureToBuffer")?,
                    )
                }
                KmtlCmdOp::BlitCopyTextureToTexture => {
                    if size < 80 {
                        return Err("truncated BlitCopyTextureToTexture command");
                    }
                    Self::BlitCopyTextureToTexture(KmtlBlitTexTex {
                        src_handle: read_u64_le(rec, 8).ok_or("bad blit tex-tex")?,
                        dst_handle: read_u64_le(rec, 16).ok_or("bad blit tex-tex")?,
                        src_slice: read_u32_le(rec, 24).ok_or("bad blit tex-tex")?,
                        src_level: read_u32_le(rec, 28).ok_or("bad blit tex-tex")?,
                        src_x: read_u32_le(rec, 32).ok_or("bad blit tex-tex")?,
                        src_y: read_u32_le(rec, 36).ok_or("bad blit tex-tex")?,
                        src_z: read_u32_le(rec, 40).ok_or("bad blit tex-tex")?,
                        w: read_u32_le(rec, 44).ok_or("bad blit tex-tex")?,
                        h: read_u32_le(rec, 48).ok_or("bad blit tex-tex")?,
                        d: read_u32_le(rec, 52).ok_or("bad blit tex-tex")?,
                        dst_slice: read_u32_le(rec, 56).ok_or("bad blit tex-tex")?,
                        dst_level: read_u32_le(rec, 60).ok_or("bad blit tex-tex")?,
                        dst_x: read_u32_le(rec, 64).ok_or("bad blit tex-tex")?,
                        dst_y: read_u32_le(rec, 68).ok_or("bad blit tex-tex")?,
                        dst_z: read_u32_le(rec, 72).ok_or("bad blit tex-tex")?,
                    })
                }
                KmtlCmdOp::BlitGenerateMipmaps => {
                    if size < 16 {
                        return Err("truncated BlitGenerateMipmaps command");
                    }
                    Self::BlitGenerateMipmaps {
                        tex_handle: read_u64_le(rec, 8).ok_or("bad generate mipmaps")?,
                    }
                }
                KmtlCmdOp::BeginRenderPass => {
                    if size < 144 {
                        return Err("truncated BeginRenderPass command");
                    }
                    let color_count = read_u32_le(rec, 8).ok_or("bad BeginRenderPass")? as usize;
                    if color_count > KMTL_MAX_COLOR_ATTACHMENTS {
                        return Err("color attachment count out of range");
                    }
                    let need = 144 + color_count * KmtlRpColorAttach::WIRE_LEN;
                    if size < need {
                        return Err("truncated BeginRenderPass color attachments");
                    }
                    let rp_flags = read_u32_le(rec, 12).ok_or("bad BeginRenderPass")?;
                    let rt_width = read_u32_le(rec, 16).ok_or("bad BeginRenderPass")?;
                    let rt_height = read_u32_le(rec, 20).ok_or("bad BeginRenderPass")?;
                    let rt_array_length = read_u32_le(rec, 24).ok_or("bad BeginRenderPass")?;
                    let default_sample_count = read_u32_le(rec, 28).ok_or("bad BeginRenderPass")?;
                    let depth =
                        KmtlRpDepthAttach::decode(&rec[32..88]).ok_or("bad depth attachment")?;
                    let stencil = KmtlRpStencilAttach::decode(&rec[88..144])
                        .ok_or("bad stencil attachment")?;
                    let mut colors = Vec::with_capacity(color_count);
                    for i in 0..color_count {
                        let off = 144 + i * KmtlRpColorAttach::WIRE_LEN;
                        colors.push(
                            KmtlRpColorAttach::decode(&rec[off..off + 80])
                                .ok_or("bad color attachment")?,
                        );
                    }
                    Self::BeginRenderPass(KmtlBeginRenderPass {
                        flags: rp_flags,
                        rt_width,
                        rt_height,
                        rt_array_length,
                        default_sample_count,
                        depth,
                        stencil,
                        colors,
                    })
                }
                KmtlCmdOp::SetRenderPipeline => {
                    if size < 16 {
                        return Err("truncated SetRenderPipeline command");
                    }
                    Self::SetRenderPipeline {
                        pso_handle: read_u64_le(rec, 8).ok_or("bad SetRenderPipeline")?,
                    }
                }
                KmtlCmdOp::SetViewport => {
                    if size < 56 {
                        return Err("truncated SetViewport command");
                    }
                    Self::SetViewport(KmtlViewportData::decode(&rec[8..56]).ok_or("bad viewport")?)
                }
                KmtlCmdOp::SetViewports => {
                    if size < 16 {
                        return Err("truncated SetViewports command");
                    }
                    let count = read_u32_le(rec, 8).ok_or("bad SetViewports")?;
                    if count == 0
                        || count > KMTL_MAX_VIEWPORTS
                        || size < 16 + (count as usize) * KmtlViewportData::WIRE_LEN
                    {
                        return Err("invalid SetViewports count");
                    }
                    let mut vps = Vec::with_capacity(count as usize);
                    for i in 0..count as usize {
                        let off = 16 + i * KmtlViewportData::WIRE_LEN;
                        vps.push(
                            KmtlViewportData::decode(&rec[off..off + 48]).ok_or("bad viewport")?,
                        );
                    }
                    Self::SetViewports(vps)
                }
                KmtlCmdOp::SetScissorRect => {
                    if size < 40 {
                        return Err("truncated SetScissorRect command");
                    }
                    Self::SetScissorRect(KmtlScissorData::decode(&rec[8..40]).ok_or("bad scissor")?)
                }
                KmtlCmdOp::SetScissorRects => {
                    if size < 16 {
                        return Err("truncated SetScissorRects command");
                    }
                    let count = read_u32_le(rec, 8).ok_or("bad SetScissorRects")?;
                    if count == 0
                        || count > KMTL_MAX_SCISSORS
                        || size < 16 + (count as usize) * KmtlScissorData::WIRE_LEN
                    {
                        return Err("invalid SetScissorRects count");
                    }
                    let mut srs = Vec::with_capacity(count as usize);
                    for i in 0..count as usize {
                        let off = 16 + i * KmtlScissorData::WIRE_LEN;
                        srs.push(
                            KmtlScissorData::decode(&rec[off..off + 32]).ok_or("bad scissor")?,
                        );
                    }
                    Self::SetScissorRects(srs)
                }
                KmtlCmdOp::SetCullMode => {
                    if size < 16 {
                        return Err("truncated SetCullMode command");
                    }
                    let mode = read_u32_le(rec, 8).ok_or("bad SetCullMode")?;
                    if mode > 2 {
                        return Err("invalid cull mode");
                    }
                    Self::SetCullMode { mode }
                }
                KmtlCmdOp::SetFrontFacingWinding => {
                    if size < 16 {
                        return Err("truncated SetFrontFacingWinding command");
                    }
                    let winding = read_u32_le(rec, 8).ok_or("bad SetFrontFacingWinding")?;
                    if winding > 1 {
                        return Err("invalid front facing winding");
                    }
                    Self::SetFrontFacingWinding { winding }
                }
                KmtlCmdOp::SetTriangleFillMode => {
                    if size < 16 {
                        return Err("truncated SetTriangleFillMode command");
                    }
                    let mode = read_u32_le(rec, 8).ok_or("bad SetTriangleFillMode")?;
                    if mode > 1 {
                        return Err("invalid triangle fill mode");
                    }
                    Self::SetTriangleFillMode { mode }
                }
                KmtlCmdOp::SetDepthStencilState => {
                    if size < 16 {
                        return Err("truncated SetDepthStencilState command");
                    }
                    Self::SetDepthStencilState {
                        state_handle: read_u64_le(rec, 8).ok_or("bad SetDepthStencilState")?,
                    }
                }
                KmtlCmdOp::SetDepthBias => {
                    if size < 24 {
                        return Err("truncated SetDepthBias command");
                    }
                    Self::SetDepthBias {
                        depth_bias: read_f32_le(rec, 8).ok_or("bad SetDepthBias")?,
                        slope_scale: read_f32_le(rec, 12).ok_or("bad SetDepthBias")?,
                        clamp: read_f32_le(rec, 16).ok_or("bad SetDepthBias")?,
                    }
                }
                KmtlCmdOp::SetDepthClipMode => {
                    if size < 16 {
                        return Err("truncated SetDepthClipMode command");
                    }
                    let mode = read_u32_le(rec, 8).ok_or("bad SetDepthClipMode")?;
                    if mode > 1 {
                        return Err("invalid depth clip mode");
                    }
                    Self::SetDepthClipMode { mode }
                }
                KmtlCmdOp::SetStencilRef => {
                    if size < 16 {
                        return Err("truncated SetStencilRef command");
                    }
                    let front = read_u32_le(rec, 8).ok_or("bad SetStencilRef")?;
                    let back = if (flags & 1) != 0 {
                        read_u32_le(rec, 12).ok_or("bad SetStencilRef")?
                    } else {
                        front
                    };
                    Self::SetStencilRef {
                        front,
                        back,
                        separate: (flags & 1) != 0,
                    }
                }
                KmtlCmdOp::SetBlendColor => {
                    if size < 24 {
                        return Err("truncated SetBlendColor command");
                    }
                    Self::SetBlendColor {
                        r: read_f32_le(rec, 8).ok_or("bad SetBlendColor")?,
                        g: read_f32_le(rec, 12).ok_or("bad SetBlendColor")?,
                        b: read_f32_le(rec, 16).ok_or("bad SetBlendColor")?,
                        a: read_f32_le(rec, 20).ok_or("bad SetBlendColor")?,
                    }
                }
                KmtlCmdOp::DrawPrimitives => {
                    if size < 48 {
                        return Err("truncated DrawPrimitives command");
                    }
                    let primitive_type = read_u32_le(rec, 8).ok_or("bad DrawPrimitives")?;
                    if primitive_type > 4 {
                        return Err("invalid primitive type");
                    }
                    Self::DrawPrimitives {
                        primitive_type,
                        vertex_start: read_u64_le(rec, 16).ok_or("bad DrawPrimitives")?,
                        vertex_count: read_u64_le(rec, 24).ok_or("bad DrawPrimitives")?,
                        instance_count: read_u64_le(rec, 32).ok_or("bad DrawPrimitives")?,
                        base_instance: read_u64_le(rec, 40).ok_or("bad DrawPrimitives")?,
                    }
                }
                KmtlCmdOp::DrawIndexedPrimitives => {
                    if size < 64 {
                        return Err("truncated DrawIndexedPrimitives command");
                    }
                    let primitive_type = read_u32_le(rec, 8).ok_or("bad DrawIndexed")?;
                    let index_type = read_u32_le(rec, 12).ok_or("bad DrawIndexed")?;
                    if primitive_type > 4 || index_type > 1 {
                        return Err("invalid primitive or index type");
                    }
                    Self::DrawIndexedPrimitives {
                        primitive_type,
                        index_type,
                        index_count: read_u64_le(rec, 16).ok_or("bad DrawIndexed")?,
                        index_buf_handle: read_u64_le(rec, 24).ok_or("bad DrawIndexed")?,
                        index_buf_offset: read_u64_le(rec, 32).ok_or("bad DrawIndexed")?,
                        instance_count: read_u64_le(rec, 40).ok_or("bad DrawIndexed")?,
                        base_vertex: read_i64_le(rec, 48).ok_or("bad DrawIndexed")?,
                        base_instance: read_u64_le(rec, 56).ok_or("bad DrawIndexed")?,
                    }
                }
                KmtlCmdOp::DrawPrimitivesIndirect => {
                    if size < 32 {
                        return Err("truncated DrawPrimitivesIndirect command");
                    }
                    let primitive_type = read_u32_le(rec, 8).ok_or("bad DrawIndirect")?;
                    if primitive_type > 4 {
                        return Err("invalid primitive type");
                    }
                    Self::DrawPrimitivesIndirect {
                        primitive_type,
                        buf_handle: read_u64_le(rec, 16).ok_or("bad DrawIndirect")?,
                        buf_offset: read_u64_le(rec, 24).ok_or("bad DrawIndirect")?,
                    }
                }
                KmtlCmdOp::DrawIndexedPrimitivesIndirect => {
                    if size < 48 {
                        return Err("truncated DrawIndexedPrimitivesIndirect command");
                    }
                    let primitive_type = read_u32_le(rec, 8).ok_or("bad DrawIndexedIndirect")?;
                    let index_type = read_u32_le(rec, 12).ok_or("bad DrawIndexedIndirect")?;
                    if primitive_type > 4 || index_type > 1 {
                        return Err("invalid primitive or index type");
                    }
                    Self::DrawIndexedPrimitivesIndirect {
                        primitive_type,
                        index_type,
                        index_buf_handle: read_u64_le(rec, 16).ok_or("bad DrawIndexedIndirect")?,
                        index_buf_offset: read_u64_le(rec, 24).ok_or("bad DrawIndexedIndirect")?,
                        indirect_buf_handle: read_u64_le(rec, 32)
                            .ok_or("bad DrawIndexedIndirect")?,
                        indirect_buf_offset: read_u64_le(rec, 40)
                            .ok_or("bad DrawIndexedIndirect")?,
                    }
                }
                KmtlCmdOp::PresentDrawable => {
                    if size < 48 {
                        return Err("truncated PresentDrawable command");
                    }
                    Self::PresentDrawable(KmtlCmdPresentDrawable {
                        surface_handle: read_u64_le(rec, 8).ok_or("bad PresentDrawable")?,
                        drawable_id: read_u64_le(rec, 16).ok_or("bad PresentDrawable")?,
                        flags: read_u32_le(rec, 24).ok_or("bad PresentDrawable")?,
                        target_time_ns: read_u64_le(rec, 32).ok_or("bad PresentDrawable")?,
                        min_duration_ns: read_u64_le(rec, 40).ok_or("bad PresentDrawable")?,
                    })
                }
            };
            cmds.push(cmd);
        }
        Ok(cmds)
    }
}

/// Compact 32-byte input event matching `struct kmtl_input_event` in `kmtl_proto.h`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KmtlInputEvent {
    pub timestamp_ns: u64,
    pub ev_type: u16,
    pub code: u16,
    pub flags: u32,
    pub x_q16: i32,
    pub y_q16: i32,
    pub dx_q16: i32,
    pub dy_q16: i32,
}

impl KmtlInputEvent {
    pub const WIRE_LEN: usize = KMTL_INPUT_EVENT_WIRE_LEN;

    pub fn is_motion_like(&self) -> bool {
        matches!(
            self.ev_type,
            KMTL_IN_EV_PTR_MOVE | KMTL_IN_EV_SCROLL | KMTL_IN_EV_TOUCH_MOVE
        )
    }

    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.timestamp_ns.to_le_bytes());
        out.extend_from_slice(&self.ev_type.to_le_bytes());
        out.extend_from_slice(&self.code.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&self.x_q16.to_le_bytes());
        out.extend_from_slice(&self.y_q16.to_le_bytes());
        out.extend_from_slice(&self.dx_q16.to_le_bytes());
        out.extend_from_slice(&self.dy_q16.to_le_bytes());
    }

    pub fn decode(buf: &[u8]) -> Option<Self> {
        if buf.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            timestamp_ns: u64::from_le_bytes(buf[0..8].try_into().ok()?),
            ev_type: u16::from_le_bytes(buf[8..10].try_into().ok()?),
            code: u16::from_le_bytes(buf[10..12].try_into().ok()?),
            flags: u32::from_le_bytes(buf[12..16].try_into().ok()?),
            x_q16: i32::from_le_bytes(buf[16..20].try_into().ok()?),
            y_q16: i32::from_le_bytes(buf[20..24].try_into().ok()?),
            dx_q16: i32::from_le_bytes(buf[24..28].try_into().ok()?),
            dy_q16: i32::from_le_bytes(buf[28..32].try_into().ok()?),
        })
    }
}

/// 24-byte input source capability metadata matching `struct kmtl_input_caps`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KmtlInputCaps {
    pub tier: u32,
    pub source_max_hz: u32,
    pub ring_capacity: u32,
    pub cap_flags: u32,
    pub reserved: [u32; 2],
}

impl Default for KmtlInputCaps {
    fn default() -> Self {
        Self {
            tier: KMTL_INPUT_TIER_WEB_COALESCED,
            source_max_hz: 0,
            ring_capacity: 512,
            cap_flags: KMTL_INPUT_CAP_REL_PTR | KMTL_INPUT_CAP_ABS_PTR | KMTL_INPUT_CAP_SCROLL,
            reserved: [0; 2],
        }
    }
}

impl KmtlInputCaps {
    pub const WIRE_LEN: usize = KMTL_INPUT_CAPS_WIRE_LEN;

    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.tier.to_le_bytes());
        out.extend_from_slice(&self.source_max_hz.to_le_bytes());
        out.extend_from_slice(&self.ring_capacity.to_le_bytes());
        out.extend_from_slice(&self.cap_flags.to_le_bytes());
        out.extend_from_slice(&self.reserved[0].to_le_bytes());
        out.extend_from_slice(&self.reserved[1].to_le_bytes());
    }

    pub fn decode(buf: &[u8]) -> Option<Self> {
        if buf.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            tier: u32::from_le_bytes(buf[0..4].try_into().ok()?),
            source_max_hz: u32::from_le_bytes(buf[4..8].try_into().ok()?),
            ring_capacity: u32::from_le_bytes(buf[8..12].try_into().ok()?),
            cap_flags: u32::from_le_bytes(buf[12..16].try_into().ok()?),
            reserved: [
                u32::from_le_bytes(buf[16..20].try_into().ok()?),
                u32::from_le_bytes(buf[20..24].try_into().ok()?),
            ],
        })
    }
}

/// 48-byte header returned by `KMTL_OP_POLL_INPUT` matching `struct kmtl_input_poll_resp`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KmtlInputPollResp {
    pub caps: KmtlInputCaps,
    pub count: u32,
    pub pending: u32,
    pub coalesced_count: u64,
    pub dropped_count: u64,
}

impl KmtlInputPollResp {
    pub const WIRE_LEN: usize = KMTL_INPUT_POLL_RESP_WIRE_LEN;

    pub fn encode_into(&self, out: &mut Vec<u8>) {
        self.caps.encode_into(out);
        out.extend_from_slice(&self.count.to_le_bytes());
        out.extend_from_slice(&self.pending.to_le_bytes());
        out.extend_from_slice(&self.coalesced_count.to_le_bytes());
        out.extend_from_slice(&self.dropped_count.to_le_bytes());
    }

    pub fn decode(buf: &[u8]) -> Option<Self> {
        if buf.len() < Self::WIRE_LEN {
            return None;
        }
        Some(Self {
            caps: KmtlInputCaps::decode(&buf[0..24])?,
            count: u32::from_le_bytes(buf[24..28].try_into().ok()?),
            pending: u32::from_le_bytes(buf[28..32].try_into().ok()?),
            coalesced_count: u64::from_le_bytes(buf[32..40].try_into().ok()?),
            dropped_count: u64::from_le_bytes(buf[40..48].try_into().ok()?),
        })
    }
}
