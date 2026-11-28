pub mod backend;
pub mod device;
pub mod proto;
pub mod shm_alloc;

#[cfg(test)]
mod tests;

pub use backend::{
    BackendError, CommitTiming, CompileSourceRequest, DeviceCaps, FunctionConstant, FunctionInfo,
    MetalBackend, MockMetalBackend, PipelineInfo, UnavailableMetalBackend,
};
pub use device::{HostMetalOp, VirtioMetal};
pub use proto::{
    KmtlCmd, KmtlCmdOp, KmtlCompileOpts, KmtlDeviceConfig, KmtlDeviceInfo, KmtlFuncConst,
    KmtlFunctionReq, KmtlMacro, KmtlOpcode, KmtlReqHdr, KmtlRespHdr, KmtlStatus,
    DEFAULT_METAL_PCI_SLOT, DEFAULT_METAL_SHM_MIB, KMTL_COMMIT_WAIT_COMPLETED,
    KMTL_COMMIT_WAIT_SCHEDULED, KMTL_DEV_CFG_LEN, KMTL_DEV_INFO_LEN, KMTL_FAM_APPLE1,
    KMTL_FAM_APPLE7, KMTL_FAM_COMMON1, KMTL_FAM_COMMON2, KMTL_FAM_COMMON3, KMTL_FAM_METAL3,
    KMTL_FEAT_BFLOAT16, KMTL_FEAT_DMA_COHERENT, KMTL_FEAT_NATIVE_METALLIB,
    KMTL_FEAT_SIMDGROUP_MATRIX, KMTL_FEAT_UNIFIED_MEMORY, KMTL_MAGIC, KMTL_MAX_BUFFERS_PER_CLIENT,
    KMTL_MAX_BUFFER_SLOTS, KMTL_MAX_CMD_PAYLOAD, KMTL_MAX_FNS_PER_CLIENT, KMTL_MAX_IN_PAYLOAD,
    KMTL_MAX_LIBS_PER_CLIENT, KMTL_MAX_OUT_PAYLOAD, KMTL_MAX_PSOS_PER_CLIENT,
    KMTL_MAX_QUEUES_PER_CLIENT, KMTL_MAX_SET_BYTES, KMTL_PCI_CLASS_CODE, KMTL_PCI_DEVICE_ID,
    KMTL_PCI_VENDOR_ID, KMTL_PROTO_VERSION, KMTL_REQ_HDR_LEN, KMTL_RESP_HDR_LEN,
    KMTL_SHM_REGION_ID, KMTL_VIRTIO_DEVICE_ID,
};
