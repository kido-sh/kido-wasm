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
pub const KMTL_MAX_CMD_PAYLOAD: usize = 4 * 1024 * 1024;
pub const KMTL_MAX_CMDS_PER_COMMIT: usize = 8192;
pub const KMTL_MAX_DISPATCHES_PER_COMMIT: usize = 1024;
pub const KMTL_MAX_SET_BYTES_PER_COMMIT: usize = 256 * 1024;
pub const KMTL_MAX_OUT_PAYLOAD: usize = 1024 * 1024;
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
            _ => None,
        }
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
    ErrInval = -22,
    ErrNospc = -28,
    ErrUnsupp = -95,
    ErrCompile = -100,
    ErrGpu = -101,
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
    BeginBlit = 20,
    BlitCopyBuffer = 21,
    BlitFillBuffer = 22,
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
            20 => Some(Self::BeginBlit),
            21 => Some(Self::BlitCopyBuffer),
            22 => Some(Self::BlitFillBuffer),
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
#[derive(Debug, Clone, PartialEq, Eq)]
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
}

impl KmtlCmd {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let push_hdr = |buf: &mut Vec<u8>, op: KmtlCmdOp, size: u32| {
            buf.extend_from_slice(&(op as u16).to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&size.to_le_bytes());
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
                || (op_raw == KmtlCmdOp::BeginCompute as u16 && flags == 1);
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
                KmtlCmdOp::SetBuffer => {
                    if size < 32 {
                        return Err("truncated SetBuffer command");
                    }
                    let index = read_u32_le(rec, 8).ok_or("bad SetBuffer")?;
                    if index >= KMTL_MAX_BUFFER_SLOTS {
                        return Err("buffer slot out of range");
                    }
                    Self::SetBuffer {
                        index,
                        buf_handle: read_u64_le(rec, 16).ok_or("bad SetBuffer")?,
                        offset: read_u64_le(rec, 24).ok_or("bad SetBuffer")?,
                    }
                }
                KmtlCmdOp::SetBufferOffset => {
                    if size < 24 {
                        return Err("truncated SetBufferOffset command");
                    }
                    let index = read_u32_le(rec, 8).ok_or("bad SetBufferOffset")?;
                    if index >= KMTL_MAX_BUFFER_SLOTS {
                        return Err("buffer slot out of range");
                    }
                    Self::SetBufferOffset {
                        index,
                        offset: read_u64_le(rec, 16).ok_or("bad SetBufferOffset")?,
                    }
                }
                KmtlCmdOp::SetBytes => {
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
                    Self::SetBytes {
                        index,
                        bytes: rec[16..16 + len as usize].to_vec(),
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
            };
            cmds.push(cmd);
        }
        Ok(cmds)
    }
}
