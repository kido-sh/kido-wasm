//! VirtIO-Metal async WebGPU host bridge, SHM aperture, checkpoint, and input FFI.

use air2_core::{TargetCaps, TargetProfile};
use kido_virtio_metal::{
    DeviceCaps, DEFAULT_METAL_SHM_MIB, KMTL_FEAT_DISPLAY, KMTL_FEAT_GRAPHICS, KMTL_FEAT_INPUT,
    KMTL_MAX_OUT_PAYLOAD,
};

use crate::smp::ActiveMachine;
use crate::{
    checked_slice, try_with_state, MetalConfig, MAX_DYNAMIC_TG_BYTES, MAX_METAL_SHM_MIB,
    MIN_METAL_SHM_MIB,
};

/// Configure browser WebGPU VirtIO-Metal capabilities before `vm_restore_snapshot` or `vm_cold_boot`.
///
/// # Safety
/// `name_ptr` must be valid for `name_len` readable bytes when `name_len > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vm_configure_metal(
    enabled: u32,
    name_ptr: *const u8,
    name_len: usize,
    shm_mib: u32,
    max_buffer_bytes: u64,
    max_tg_x: u32,
    max_tg_y: u32,
    max_tg_z: u32,
    max_tg_mem: u32,
    min_buf_align: u32,
    max_workgroups: u32,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        if enabled == 0 {
            let mut caps = DeviceCaps::default();
            caps.flags &= !(KMTL_FEAT_GRAPHICS | KMTL_FEAT_DISPLAY | KMTL_FEAT_INPUT);
            st.metal_cfg = Some(MetalConfig {
                enabled: false,
                caps,
                shm_bytes: DEFAULT_METAL_SHM_MIB * 1024 * 1024,
            });
            return 0;
        }
        let name_bytes = match unsafe { checked_slice(name_ptr, name_len, 256) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let mut caps = DeviceCaps::default();
        caps.flags |= KMTL_FEAT_GRAPHICS;
        // Display presentation is opted in via vm_configure_metal_display once OffscreenCanvas is attached.
        caps.flags &= !(KMTL_FEAT_DISPLAY | KMTL_FEAT_INPUT);
        if !name_bytes.is_empty() {
            let Ok(name_str) = std::str::from_utf8(name_bytes) else {
                return st.set_error("metal device name is not valid UTF-8".to_string());
            };
            let cleaned: String = name_str
                .chars()
                .filter(|c| !c.is_control())
                .take(127)
                .collect();
            if !cleaned.is_empty() {
                caps.name = cleaned;
            }
        }
        let clamped_mib = if shm_mib == 0 {
            DEFAULT_METAL_SHM_MIB
        } else {
            (shm_mib as usize).clamp(MIN_METAL_SHM_MIB, MAX_METAL_SHM_MIB)
        };
        let shm_bytes = clamped_mib * 1024 * 1024;
        if max_buffer_bytes > 0 {
            caps.max_buffer_length = max_buffer_bytes;
            caps.recommended_max_working_set_size = max_buffer_bytes;
        } else {
            caps.max_buffer_length = (MAX_METAL_SHM_MIB * 1024 * 1024) as u64;
            caps.recommended_max_working_set_size = caps.max_buffer_length;
        }
        if max_tg_x > 0 {
            caps.max_threads_per_threadgroup[0] = max_tg_x.clamp(1, 1024);
        }
        if max_tg_y > 0 {
            caps.max_threads_per_threadgroup[1] = max_tg_y.clamp(1, 1024);
        }
        if max_tg_z > 0 {
            caps.max_threads_per_threadgroup[2] = max_tg_z.clamp(1, 64);
        }
        if max_tg_mem > 0 {
            let min_tg_mem = TargetCaps::from_profile(TargetProfile::WebGpu)
                .max_workgroup_memory
                .max(16384);
            caps.max_threadgroup_memory_length = max_tg_mem.clamp(min_tg_mem, MAX_DYNAMIC_TG_BYTES);
        }
        if min_buf_align > 0 {
            caps.min_buffer_offset_alignment = (min_buf_align as u64).clamp(1, 4096);
        }
        if max_workgroups > 0 {
            caps.max_workgroups_per_dimension = max_workgroups;
        }
        st.metal_cfg = Some(MetalConfig {
            enabled: true,
            caps,
            shm_bytes,
        });
        0
    })
}

/// Enable or disable `KMTL_FEAT_DISPLAY` (live `OffscreenCanvas` display presentation)
/// after `vm_configure_metal` and before VM boot/restore.
#[no_mangle]
pub extern "C" fn vm_configure_metal_display(enabled: u32) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        let Some(ref mut cfg) = st.metal_cfg else {
            return st.set_error("vm_configure_metal must be called first".to_string());
        };
        if enabled != 0 && cfg.enabled {
            cfg.caps.flags |= KMTL_FEAT_DISPLAY | KMTL_FEAT_INPUT;
        } else {
            cfg.caps.flags &= !(KMTL_FEAT_DISPLAY | KMTL_FEAT_INPUT);
        }
        0
    })
}

/// Return pointer to the VirtIO-Metal 64-bit SHM BAR4 backing memory in Wasm linear memory.
/// Returns null if VirtIO-Metal WebGPU SHM is not active.
#[no_mangle]
pub extern "C" fn vm_metal_shm_ptr() -> *mut u8 {
    try_with_state(std::ptr::null_mut(), |st| {
        st.metal_shm
            .as_ref()
            // SAFETY: Wasm linear memory is single-threaded; JS reads/writes the SHM view
            // strictly between Wasm exports and re-fetches it before/after every `await`.
            .map_or(std::ptr::null_mut(), |s| unsafe { s.raw_ptr() })
    })
}

/// Return byte length of the VirtIO-Metal 64-bit SHM BAR4 backing memory.
#[no_mangle]
pub extern "C" fn vm_metal_shm_len() -> usize {
    try_with_state(0, |st| {
        st.metal_shm
            .as_ref()
            .map_or(0, |s| usize::try_from(s.size()).unwrap_or(0))
    })
}

/// Return the current VirtIO-Metal reset generation counter so JS can reset its WebGPU bridge.
#[no_mangle]
pub extern "C" fn vm_metal_reset_gen() -> u64 {
    try_with_state(0, |st| {
        st.machine.as_ref().map_or(0, ActiveMachine::metal_reset_gen)
    })
}

/// Return `1` if VirtIO-Metal has a pending async host-delegated request waiting for JS WebGPU.
#[no_mangle]
pub extern "C" fn vm_metal_has_pending_req() -> u32 {
    try_with_state(0, |st| {
        u32::from(
            st.machine
                .as_ref()
                .is_some_and(ActiveMachine::has_pending_metal_req),
        )
    })
}

/// Pop the next pending async VirtIO-Metal host request into the staging buffer and return its byte length.
#[no_mangle]
pub extern "C" fn vm_metal_take_req() -> usize {
    try_with_state(0, |st| {
        let Some(ref mut machine) = st.machine else {
            st.metal_req_staging.clear();
            return 0;
        };
        match machine.take_metal_req() {
            Some(req) => {
                st.metal_req_staging = req;
                st.metal_req_staging.len()
            }
            None => {
                st.metal_req_staging.clear();
                0
            }
        }
    })
}

/// Pointer to the most recently popped VirtIO-Metal host request (valid until next `vm_metal_take_req`).
#[no_mangle]
pub extern "C" fn vm_metal_req_ptr() -> *const u8 {
    try_with_state(std::ptr::null(), |st| st.metal_req_staging.as_ptr())
}

/// Complete an async VirtIO-Metal host request, writing the VQ0 used descriptor and asserting PCI INTx IRQ.
///
/// # Safety
/// `extra_ptr` must be valid for `extra_len` readable bytes when `extra_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_metal_complete_req(
    req_id: u64,
    status: i32,
    arg0: u64,
    arg1: u64,
    extra_ptr: *const u8,
    extra_len: usize,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        let extra = match unsafe { checked_slice(extra_ptr, extra_len, KMTL_MAX_OUT_PAYLOAD) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let Some(ref mut machine) = st.machine else {
            return st.set_error("no active VM instance".to_string());
        };
        match machine.complete_metal_req(req_id, status, arg0, arg1, extra) {
            Ok(()) => 0,
            Err(e) => st.set_error(e),
        }
    })
}

/// Flush any queued VirtIO-Metal completions into VQ0 and sync device IRQs without stepping vCPUs.
#[no_mangle]
pub extern "C" fn vm_metal_flush_completions() -> u32 {
    try_with_state(0, |st| {
        if let Some(ref mut machine) = st.machine {
            machine.flush_metal_completions();
            u32::from(machine.has_pending_metal_req())
        } else {
            0
        }
    })
}

/// Attach a serialized WebGPU host checkpoint blob (`KMGP`) to be embedded in the next `vm_save_snapshot`.
///
/// # Safety
/// `ptr` must be valid for `len` readable bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_metal_set_host_checkpoint(ptr: *const u8, len: usize) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        let data = match unsafe { checked_slice(ptr, len, 96 * 1024 * 1024) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let Some(ref mut machine) = st.machine else {
            return st.set_error("no active VM instance".to_string());
        };
        machine.set_metal_host_checkpoint(data.to_vec());
        0
    })
}

/// Pointer to the restored WebGPU host checkpoint blob extracted by `vm_restore_snapshot`.
#[no_mangle]
pub extern "C" fn vm_metal_host_checkpoint_ptr() -> *const u8 {
    try_with_state(std::ptr::null(), |st| st.metal_host_checkpoint.as_ptr())
}

/// Byte length of the restored WebGPU host checkpoint blob extracted by `vm_restore_snapshot`.
#[no_mangle]
pub extern "C" fn vm_metal_host_checkpoint_len() -> usize {
    try_with_state(0, |st| st.metal_host_checkpoint.len())
}

/// Release memory backing the restored WebGPU host checkpoint blob after JS import.
#[no_mangle]
pub extern "C" fn vm_metal_clear_host_checkpoint() {
    try_with_state((), |st| {
        st.metal_host_checkpoint.clear();
        st.metal_host_checkpoint.shrink_to_fit();
    });
}

/// Push a batch of packed 32-byte little-endian `KmtlInputEvent` records into VirtIO-Metal.
/// Returns the number of events accepted (`>= 0`) or `-1` on error.
///
/// # Safety
/// `ptr` must be valid for `len` readable bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_metal_push_input_events(ptr: *const u8, len: usize) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        let raw = match unsafe { checked_slice(ptr, len, 65_536) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let Some(ref mut machine) = st.machine else {
            return 0;
        };
        machine.metal_push_input_events(raw) as i32
    })
}

/// Update VirtIO-Metal input capability metadata (`tier`, `source_max_hz`, `cap_flags`).
#[no_mangle]
pub extern "C" fn vm_metal_set_input_caps(tier: u32, source_max_hz: u32, cap_flags: u32) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        let Some(ref mut machine) = st.machine else {
            return 0;
        };
        machine.metal_set_input_caps(tier, source_max_hz, cap_flags);
        0
    })
}

/// Clear all pending input events from VirtIO-Metal (e.g. on surface close or VM reset).
#[no_mangle]
pub extern "C" fn vm_metal_clear_input_queue() -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        let Some(ref mut machine) = st.machine else {
            return 0;
        };
        machine.metal_clear_input_queue();
        0
    })
}
